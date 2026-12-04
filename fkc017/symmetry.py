"""Lift learned factor rules by variable renaming, with no reference inputs."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from fkc004.lineage import dump
from fkc016.learner import measure

from .context import subpower
from .factor import mask_for_observations, powers
from .run import experiment_settings
from .source import E1, hypotheses


def coordinate_maps(grid, k):
    names = list(permutations(range(grid.shape[1])))
    power = powers(k, grid.shape[1])
    maps = np.stack([grid[:, p] @ power for p in names])
    return names, maps


def lift(k, tables, maps, key, rules, rule_ids):
    remaining = np.arange(len(tables))
    proofs = {}
    for rid in rule_ids:
        rule = rules[rid]
        coordinates = maps[:, [key[j] for j in rule["columns"]]]
        codec = powers(k, coordinates.shape[1])
        mask = int(rule["observations"], 16)
        accept = np.array([bool(mask & (1 << p)) for p in range(k**coordinates.shape[1])])
        values = tables[remaining[:, None, None], coordinates]
        failed = ~accept[values @ codec]
        excludes = failed.any(axis=1)
        for i in np.flatnonzero(excludes):
            permutation = int(failed[i].argmax())
            proofs[int(remaining[i])] = [int(rid), permutation, values[i, permutation].tolist()]
        remaining = remaining[~excludes]
    return sorted(proofs.items())


def rebuild(k, primitive, grid, key, rules, chosen):
    masks = {}
    for rid in chosen:
        coordinates = [key[j] for j in rules[rid]["columns"]]
        relation = subpower(k, primitive, grid, coordinates, E1["parameters"]["state_cap"])
        mask = mask_for_observations(k, relation["states"])
        if mask != rules[rid]["observations"]:
            raise ValueError("A factor mask changed on native replay")
        masks[str(rid)] = {"coordinates": coordinates, "states": len(relation["states"]),
                           "compositions": relation["compositions"], "mask": mask}
    return masks


def diagnostic(directory):
    times = {}
    raw = measure(times, "reopen_native", lambda: json.loads((directory/"learner.json").read_bytes()))
    tables = measure(times, "authenticate_and_load", hypotheses)
    k, _, grid, primitive = experiment_settings()
    key = raw["active"]["raw"]["context"]
    factored = raw["factor"]["raw"]
    names, maps = measure(times, "compile_permutations", lambda: coordinate_maps(grid, k))
    rules, chosen = factored["rules"], factored["selected"]
    compact = measure(times, "lift_compact", lambda: lift(k, tables, maps, key, rules, chosen))
    full = measure(times, "lift_full", lambda: lift(k, tables, maps, key, rules, range(len(rules))))
    regenerated = measure(times, "rebuild_compact", lambda: rebuild(k, primitive, grid, key, rules, chosen))
    dump(directory/"symmetry.json", {"permutations": names, "compact": compact, "full": full,
                                     "regenerated": regenerated, "timings": times})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    diagnostic(parser.parse_args().run_dir)
