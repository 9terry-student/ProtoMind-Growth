"""Construct and consolidate smaller laws from the new synchronized relation."""
from hashlib import sha256
from itertools import combinations

import numpy as np

from fkc013.source import orbit

from .source import E2


def powers(k, width):
    return np.array([k**j for j in reversed(range(width))])


def mask_for_observations(k, states):
    rows = np.asarray(states)
    projected = set((rows @ powers(k, rows.shape[1])).tolist())
    return format(sum(1 << code for code in projected), "x")


def partition(k, arity, tables):
    cutoff = E2["parameters"]["holdout_hash_byte_cutoff"]
    keys = [orbit(k, arity, row) for row in tables]
    return {name: [i for i, key in enumerate(keys) if (sha256(key).digest()[0] < cutoff) == held_out]
            for name, held_out in (("development", False), ("holdout", True))}


def factor(k, states, width):
    rules = []
    for columns in combinations(range(states.shape[1]), width):
        rules.append({"columns": columns, "observations": mask_for_observations(k, states[:, columns])})
    return rules


def screen(k, key, rules, tables):
    if not rules:
        return []
    width = len(rules[0]["columns"])
    codecs = powers(k, width)
    projected = tables[:, key]
    rejected = []
    for rule in rules:
        mask = int(rule["observations"], 16)
        allowed = np.fromiter((bool(mask & (1 << x)) for x in range(k**width)), dtype=bool)
        codes = projected[:, rule["columns"]] @ codecs
        rejected.append(set(np.flatnonzero(~allowed[codes]).tolist()))
    return rejected


def select(development, limit):
    uncovered = set().union(*development)
    choices = []
    while uncovered and len(choices) < limit:
        idx = max(range(len(development)), key=lambda j: len(development[j] & uncovered))
        choices.append(idx)
        uncovered -= development[idx]
    return choices


def format_results(key, rules, partitions, masks, choices, tables):
    scopes = {}
    for scope, ids in partitions.items():
        failures = masks[scope]
        excluded = set().union(*failures)
        compact = set().union(*(failures[i] for i in choices))
        first = {}
        for j, fail in enumerate(failures):
            for i in sorted(fail):
                first.setdefault(ids[i], j)
        scopes[scope] = {"ids": ids, "full_rejections": sorted(ids[i] for i in excluded),
                         "compact_rejections": sorted(ids[i] for i in compact),
                         "first_failed_rule": sorted(first.items())}

    example = next((pair for scoped in scopes.values() for pair in scoped["first_failed_rule"]), None)
    if example is not None:
        row, rule = example
        coordinates = [key[j] for j in rules[rule]["columns"]]
        example = {"candidate": row, "rule": rule, "coordinates": coordinates,
                   "observed": tables[row, coordinates].tolist()}
    return {"rules": rules, "selected": choices, "scopes": scopes, "example": example}
