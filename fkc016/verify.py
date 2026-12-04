"""Independent FKC-016 reference, including completeness and proof replay."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, permutations, product
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns
from zipfile import ZipFile

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc015.readout import orbit_code, scalar_closure

from .source import PHASE, WORLD, inherited


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_body(k, primitive, body, env):
    if isinstance(body, int):
        return env[body]
    symbol, *children = body
    rank, table = primitive[symbol]
    require(len(children) == rank, "Malformed term witness")
    index = 0
    for child in children:
        index = k * index + exact_body(k, primitive, child, env)
    return table[index]


def check_closure(k, prim, claim, expected, layers):
    arity = claim["arity"]
    grid = list(product(range(k), repeat=arity))
    rows = claim["operators"]
    require(claim["stable"] and claim["counts"] == layers, "Closure layers mismatch")
    require({tuple(o["table"]) for o in rows} == expected and len(rows) == len(expected),
            "Complete closure set mismatch")
    for row in rows:
        rebuilt = [exact_body(k, prim, row["body"], env) for env in grid]
        require(rebuilt == row["table"], "Term witness does not evaluate to the claimed table")


def reconstruct(k, domains):
    """Join rows by shared table entries in fixed view order."""
    grid = list(product(range(k), repeat=4))
    ternary = list(product(range(k), repeat=3))
    views = []
    for i, j in combinations(range(4), 2):
        order = list(range(4))
        order[j] = i
        names = sorted(set(order))
        view = tuple(names.index(x) for x in order)
        positions = [grid.index(tuple(t[axis] for axis in view)) for t in ternary]
        views.append((view, positions))
    views.sort()
    partial = [({}, ())]
    for _, indices in views:
        shared = sorted(set(partial[0][0]).intersection(indices))
        pattern = {}
        for idx, tab in enumerate(domains):
            assignment = dict(zip(indices, tab, strict=True))
            key = tuple(assignment[i] for i in shared)
            pattern.setdefault(key, []).append((assignment, idx))
        partial = [(earlier | newer, ids + (idx,))
                   for earlier, ids in partial
                   for newer, idx in pattern.get(tuple(earlier[i] for i in shared), ())]
    return [v for v, _ in views], {tuple(assignment[i] for i in range(len(grid))): ids
                                  for assignment, ids in partial}


def primitive_catalogue(k, primitive):
    """Rebuild every generated carrier relation independently of inherited tables."""
    _, table = primitive[0]
    require(len(primitive) == 1 and primitive[0][0] == 2, "Reference expects the registered algebra")

    keys = set()
    for width in (2, 3):
        grid = list(product(range(k), repeat=width))
        substitutions = list(permutations(range(width)))
        # Compute the exact operation on the full carrier power once.
        multiplication = [[grid.index(tuple(table[k*x+y] for x, y in zip(a, b))) for b in grid]
                          for a in grid]
        for seed in combinations_with_replacement(range(len(grid)), 3):
            seen = set(seed)
            todo = list(sorted(seen))
            for i, a in enumerate(todo):
                for b in todo[:i+1]:
                    for p in (multiplication[a][b], multiplication[b][a]):
                        if p not in seen:
                            seen.add(p)
                            todo.append(p)
            if len(seen) < len(grid):
                keys.add(min(tuple(sorted(tuple(grid[r][i] for i in p) for r in seen))
                             for p in substitutions))
    return keys


def closure_of_basis(k, primitive, basis):
    reached = set(basis)
    while True:
        expanded = reached | {tuple(exact_body(k, primitive, [0, 0, 1], arguments)
                                    for arguments in zip(a, b))
                              for a in reached for b in reached}
        if expanded == reached:
            return reached
        reached = expanded


def exclusion_scan(k, points, candidates):
    """Independent batch lookup with relation elements encoded in carrier radix."""
    width = len(points[0])
    coords = np.array(list(product(points, repeat=4)), dtype=np.intp)
    input_indices = np.einsum("acw,c->aw", coords, np.array([k**3, k**2, k, 1]))
    output_powers = np.array([k**j for j in reversed(range(width))])
    valid = np.zeros(k**width, dtype=bool)
    valid[np.array(points) @ output_powers] = True
    return set(np.flatnonzero((~valid[candidates[:, input_indices] @ output_powers]).any(axis=1)).tolist())


def check_invariants(k, prim, structural, e2):
    expected = primitive_catalogue(k, prim)
    frequencies, matrices = check_rows(k, prim, structural, e2, expected)
    dev = matrices["development"]
    active = [i for i, rejected in enumerate(dev) if rejected]
    remaining = set().union(*dev)
    picked = []
    while remaining and len(picked) < 8:
        idx = min(active, key=lambda i: (-len(dev[i] & remaining), i))
        remaining -= dev[idx]
        picked.append(idx)
        active.remove(idx)
    require(e2["portfolios"] == {"greedy": picked,
                                 "fixed": [i for i, r in enumerate(dev) if r][:len(picked)]},
            "Development-only portfolio could not be reconstructed")
    return frequencies, matrices


def check_rows(k, prim, structural, raw, expected_relations):
    require(set(raw["orbits"]) == {"development", "holdout"}, "Incomplete screening cohorts")
    catalogue = [tuple(map(tuple, r["relation"])) for r in raw["rules"]]
    require(catalogue == sorted(expected_relations, key=lambda r: (len(r[0]), len(r), r)),
            "Native carrier relation family mismatch")
    for rule, relation in zip(raw["rules"], catalogue, strict=True):
        require(closure_of_basis(k, prim, tuple(map(tuple, rule["basis"]))) == set(relation),
                "A generated relation basis does not produce the advertised relation")

    partition = {}
    for table in structural:
        representative = bytes.fromhex(orbit_code(k, 4, table))
        partition.setdefault(tuple(representative), []).append(table)
    frequencies = {rep: len(tables) for rep, tables in partition.items()}
    matrices = {}
    for scope, rows in raw["orbits"].items():
        reps = [tuple(row["table"]) for row in rows]
        expected = sorted(rep for rep in partition if
                          (sha256(bytes(rep)).digest()[0] < 128) == (scope == "holdout"))
        require(reps == expected, "Incorrect argument orbit partition")
        tables = np.asarray(reps, dtype=np.uint8)
        recorded = [[] for _ in reps]
        sets = []
        for rule_idx, relation in enumerate(catalogue):
            excluded = exclusion_scan(k, relation, tables)
            for i in excluded:
                recorded[i].append(rule_idx)
            sets.append(excluded)
        matrices[scope] = sets
        for row, failed in zip(rows, recorded, strict=True):
            require(failed == row["failed_rules"], "Preservation exclusions mismatch")
            witness = row["witness"]
            if not failed:
                require(witness is None, "Unexpected counterexample")
                continue
            require(witness["rule"] == failed[0], "Unexpected counterexample rule")
            relation = catalogue[witness["rule"]]
            pts = list(map(tuple, witness["inputs"]))
            require(len(pts) == 4 and all(p in relation for p in pts), "Malformed counterexample inputs")
            answer = []
            for coordinate in zip(*pts):
                pos = sum(v*k**(3-i) for i, v in enumerate(coordinate))
                answer.append(row["table"][pos])
            require(answer == witness["output"] and tuple(answer) not in relation,
                    "Counterexample does not violate the relation")

    return frequencies, matrices


def rank_catalogue(k, closure):
    """Read exact projections of the independent quaternary term universe."""
    tables = np.array(sorted(closure), dtype=np.uint8)
    result = set()
    for width in (2, 3):
        grid = list(product(range(k), repeat=width))
        power = np.array([k**j for j in reversed(range(width))])
        generator_choices = np.array(list(combinations_with_replacement(range(len(grid)), 4)))
        indices = np.array(grid)[generator_choices].transpose(0, 2, 1) @ np.array([k**3, k**2, k, 1])
        masks = set()
        for batch in np.array_split(indices, 64):
            values = tables[:, batch] @ power
            masks.update(np.bitwise_or.reduce(np.left_shift(np.uint32(1), values), axis=0).tolist())
        for mask in masks:
            if mask == (1 << len(grid)) - 1:
                continue
            relation = [row for i, row in enumerate(grid) if mask & (1 << i)]
            result.add(min(tuple(sorted(tuple(row[i] for i in p) for row in relation))
                           for p in permutations(range(width))))
    return result


def rank_report(k, prim, structural, closure, original, rank):
    old = {tuple(map(tuple, rule["relation"])) for rule in original["rules"]}
    catalogue = rank_catalogue(k, closure)
    require(old <= catalogue, "Lower rank relation family missing from rank-four reference")
    raw = rank["diagnostic"]
    frequencies, matrices = check_rows(k, prim, structural, raw, catalogue - old)
    cuts = {}
    for scope, sets in matrices.items():
        excluded = set().union(*sets)
        reps = [tuple(row["table"]) for row in raw["orbits"][scope]]
        require(all(reps[i] not in closure for i in excluded), "Diagnostic falsely rejected a term")
        old_cuts = {tuple(row["table"]) for row in original["orbits"][scope] if row["failed_rules"]}
        new_cuts = {reps[i] for i in excluded} - old_cuts
        cuts[scope] = {"new_excluded_orbits": len(new_cuts),
                       "new_excluded_tables": sum(frequencies[rep] for rep in new_cuts)}
    example = next((row for rows in raw["orbits"].values() for row in rows if row["witness"]), None)
    return {"total_relation_counts": dict(Counter(len(relation[0]) for relation in catalogue)),
            "additional_relation_counts": dict(Counter(len(relation[0]) for relation in catalogue - old)),
            "cuts": cuts, "timings": rank["timings"],
            "example": None if example is None else {**example,
                                                    "relation": raw["rules"][example["witness"]["rule"]]}}


def metric(native, direct):
    stage_groups = {
        "warm_minors": ("authenticate_source", "minor_assembly"),
        "warm_structural": ("authenticate_source", "minor_assembly", "orbit_partition",
                            "derive_from_knowledge", "development_screen", "holdout_screen",
                            "certificate_assembly"),
        "portfolio_selection_overhead": ("portfolio_selection",),
        "derived_invariant_catalogue": ("derive_from_knowledge",),
        "primitive_invariant_catalogue": ("derive_from_primitives",),
    }
    result = {}
    for field in ("cpu_ns", "wall_ns"):
        merged = {name: [sum(sample[stage][field] for stage in stages) for sample in native]
                  for name, stages in stage_groups.items()}
        merged["direct_ternary"] = [s["3"][field] for s in direct]
        merged["direct_quaternary"] = [s["4"][field] for s in direct]
        merged["cold_structural"] = [a + b for a, b in zip(merged["warm_structural"],
                                                           merged["direct_ternary"], strict=True)]
        result[field] = {name: {"median": median(values), "min": min(values), "max": max(values)}
                         for name, values in merged.items()}
        if field == "cpu_ns":
            result["under_five_cpu_seconds"] = {name: sum(t <= 5_000_000_000 for t in times)
                                                 for name, times in merged.items()}
    return result


def report(raw, controls, timings, rank=None):
    cpu, wall = process_time_ns(), perf_counter_ns()
    k, prims = make_prims(WORLD)
    prim = [(n, np.ravel(p).tolist()) for _, n, p in prims]
    source, _ = inherited()
    closure3, layers3 = scalar_closure(k, prim, 3, 1200)
    closure4, layers4 = scalar_closure(k, prim, 4, 1200)
    check_closure(k, prim, source, closure3, layers3)
    check_closure(k, prim, controls["closure"]["3"], closure3, layers3)
    check_closure(k, prim, controls["closure"]["4"], closure4, layers4)

    e1, e2 = raw["e1"], raw["e2"]
    views, structural = reconstruct(k, [row["table"] for row in source["operators"]])
    require(set(views) == set(map(tuple, e1["views"])), "View maps differ")
    reorder = [e1["views"].index(list(view)) for view in views]
    observed = {tuple(c["table"]): tuple(c["minors"][i] for i in reorder) for c in e1["candidates"]}
    require(e1["complete"] and observed == structural and len(observed) == len(e1["candidates"]),
            "Candidate provenance or completeness mismatch")
    require(closure4 <= structural.keys(), "A certified term operation is missing from the candidate set")
    frequencies, matrices = check_invariants(k, prim, structural, e2)
    widths = [len(rule["relation"][0]) for rule in e2["rules"]]
    selectors = {"width_two": [i for i, w in enumerate(widths) if w == 2],
                 "full": list(range(len(widths))), **e2["portfolios"]}
    counts = {}
    all_gap = structural.keys() - closure4
    all_rejections = set()
    for scope, rows in e2["orbits"].items():
        reps = [tuple(row["table"]) for row in rows]
        terms = {i for i, r in enumerate(reps) if r in closure4}
        all_rejections.update(bytes(row["table"]).hex() for row in rows if row["failed_rules"])
        counts[scope] = {
            "structural_orbits": len(reps), "gap_orbits": len(reps) - len(terms),
            "gap_tables": sum(frequencies[r] for i, r in enumerate(reps) if i not in terms),
            "filters": {},
        }
        for name, choices in selectors.items():
            excluded = set().union(*(matrices[scope][i] for i in choices))
            require(not excluded & terms, f"A sound relation falsely rejected a term operation in {name}")
            counts[scope]["filters"][name] = {
                "excluded_orbits": len(excluded),
                "excluded_tables": sum(frequencies[reps[i]] for i in excluded),
            }

    example = next((row for rows in e2["orbits"].values() for row in rows if row["witness"]), None)
    summary = {"source_tables": len(closure3), "quaternary_tables": len(closure4),
            "closure_layers": {"3": layers3, "4": layers4},
            "views": len(views), "structural_tables": len(structural), "search_nodes": e1["nodes"],
            "local_gap_tables": len(all_gap), "invariant_counts": dict(Counter(widths)),
            "counts": counts, "portfolios": e2["portfolios"],
            "excluded_example": None if example is None else {
                "table": example["table"], "ternary_witness_ids": list(structural[tuple(example["table"])]),
                "rule": e2["rules"][example["witness"]["rule"]], "witness": example["witness"],
            },
            "remaining_gap_tables": [list(table) for table in sorted(all_gap)
                                     if orbit_code(k, 4, table) not in all_rejections],
            "timings": metric(timings["samples"], controls["samples"])}
    if rank is not None:
        summary["rank_diagnostic"] = rank_report(k, prim, structural, closure4, e2, rank)
    summary["assessment"] = {"cpu_ns": process_time_ns() - cpu, "wall_ns": perf_counter_ns() - wall}
    return summary


def load_artifacts(archive):
    with ZipFile(archive) as file:
        names = ["learner.json", "direct.json", "learner_timing.json"]
        if "rank.json" in file.namelist():
            names.append("rank.json")
        require(sorted(file.namelist()) == sorted(names) and file.testzip() is None,
                "Run archive has missing or corrupted entries")
        return [json.loads(file.read(name)) for name in names]


def verify():
    results = PHASE/"results"
    for line in (results/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        require(sha256((results/name).read_bytes()).hexdigest() == digest, f"Checksum mismatch for {name}")
    computed = report(*load_artifacts(results/"run.zip"))
    expected = json.loads((results/"summary.json").read_bytes())
    computed.pop("assessment")
    expected.pop("assessment")
    require(json.loads(json.dumps(computed)) == expected, "Independent scientific readout changed")
    print("Verified checksums, closure witnesses, six-view reconstruction, generated relations, all orbit exclusions and the registered readout.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.archive is None:
        verify()
    else:
        dump(args.out, report(*load_artifacts(args.archive)))
