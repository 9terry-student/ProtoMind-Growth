"""Scalar reference and certificate replay kept outside the FKC-017 learner."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns, process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc015.readout import orbit_code, scalar_closure
from fkc016.source import inherited
from fkc016.verify import check_closure, reconstruct, require

from .source import E1, E2, PHASE, WORLD


def projected(row, positions):
    return tuple(row[i] for i in positions)


def split_count(rows, positions):
    counts = Counter(projected(row, positions) for row in rows)
    return {"distinct": len(counts), "colliding_pairs": sum(n*(n-1)//2 for n in counts.values())}


def verify_selection(tables, run, seed):
    context = run["context"]
    width = len(tables[0])
    require(len(context) == len(set(context)) and all(0 <= i < width for i in context),
            "Repeated or invalid observation coordinate")
    if seed is not None:
        order = list(range(width))
        Random(seed).shuffle(order)
        require(context == order[:len(context)], "Fixed order disagrees with the registered seed")
    selection = run["selection"]
    if selection is None:
        return
    require(selection["coordinates"] == context, "Recorded selection disagrees with its context")
    prefix = []
    actual = []
    for position in context:
        require(split_count(tables, prefix)["distinct"] < len(tables), "Stopped after the first injection")
        if seed is None:
            best = min((split_count(tables, prefix + [i])["colliding_pairs"], i)
                       for i in range(width) if i not in prefix)
            require(best[1] == position, "Selected coordinate did not minimize collisions")
        prefix.append(position)
        actual.append(split_count(tables, prefix))
    require(actual == selection["selection_profile"] and actual[-1]["distinct"] == len(tables),
            "Partition trajectory or final injection did not verify")


def expected_match(tables, termset, positions, state_indices=None):
    groups = Counter(projected(row, positions) for row in tables)
    possible = {projected(row, positions) for row in termset}
    answers = {"accepted": [], "rejected": [], "unresolved": []}
    for i, row in enumerate(tables):
        observation = projected(row, positions)
        if observation not in possible:
            answers["rejected"].append(i)
        elif groups[observation] == 1:
            answers["accepted"].append(i if state_indices is None else [i, state_indices[observation]])
        else:
            answers["unresolved"].append(i)
    return answers


def local_closure(k, primitive, grid, positions):
    arity = len(grid[0])
    reached = {tuple(grid[p][j] for p in positions) for j in range(arity)}
    while True:
        step = reached | {tuple(primitive[a*k+b] for a,b in zip(left,right))
                          for left in reached for right in reached}
        if step == reached:
            return reached
        reached = step


def check_arm(k, primitive, grid, tables, termset, raw, assess_selection=False, seed=None):
    if assess_selection:
        verify_selection(tables, raw, seed)
    key = raw["context"]
    kernel = raw["closure"]
    known = set()
    decoded = []
    for i, (vector, proof) in enumerate(zip(kernel["states"], kernel["proofs"], strict=True)):
        if isinstance(proof, int):
            require(0 <= proof < len(grid[0]), "Unknown variable in the derivation")
            record = tuple(point[proof] for point in grid)
        else:
            require(len(proof) == 2 and all(0 <= p < i for p in proof), "Invalid derivation dependency")
            left, right = (decoded[p] for p in proof)
            record = tuple(primitive[a*k+b] for a,b in zip(left,right,strict=True))
        view = tuple(vector)
        require(view not in known and view == projected(record, key) and record in termset,
                "Constructive derivation failed against its full table")
        known.add(view)
        decoded.append(record)
    require(known == {projected(row, key) for row in termset}, "Projected algebra was incomplete")
    states = {tuple(r): i for i, r in enumerate(kernel["states"])}
    match = expected_match(tables, termset, key, states)
    require(match == raw["verdicts"], "Native validity verdicts do not match fiber semantics")
    for row, state in match["accepted"]:
        require(tables[row] == decoded[state], "A certified full-table reconstruction changed")
    layers = kernel["layers"]
    require(layers[-1] == layers[-2] == len(known) and kernel["compositions"] == len(known)**2,
            "Projected closure counts do not match ordered-pair saturation")
    if "prefix" in raw:
        require(len(raw["prefix"]) == len(key)+1, "A prefix is missing")
        for w, record in enumerate(raw["prefix"]):
            expected = expected_match(tables, termset, key[:w])
            require({"width": w, **{s: len(x) for s,x in expected.items()}} == record,
                    "Prefix diagnosis changed")
    return {"width": len(key), "states": len(known), "compositions": kernel["compositions"],
            "state_cells": len(key)*len(known), "closure_bytes": json_bytes(kernel),
            **{status: len(ids) for status, ids in match.items()}}


def json_bytes(value):
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def mask_for(k, observations):
    mask = 0
    for observation in observations:
        code = 0
        for val in observation:
            code = code*k+val
        mask |= 1 << code
    return format(mask, "x")


def check_factors(k, primitive, grid, tables, termset, parent, factor_record):
    key = parent["context"]
    rejected = set(parent["verdicts"]["rejected"])
    factor = factor_record["raw"]
    width = E2["parameters"]["factor_width"]
    orbit = [orbit_code(k, len(grid[0]), row) for row in tables]
    cutoff = E2["parameters"]["holdout_hash_byte_cutoff"]
    dev = {i for i, code in enumerate(orbit) if sha256(bytes.fromhex(code)).digest()[0] >= cutoff}
    hold = set(range(len(tables))) - dev
    cuts = []
    scope = list(combinations(range(len(key)), width))
    for cols, rule in zip(scope, factor["rules"], strict=True):
        require(list(cols) == rule["columns"], "Local rule context catalogue changed")
        positions = [key[j] for j in cols]
        images = {projected(row, positions) for row in termset}
        require(mask_for(k, images) == rule["observations"], "Local rule observations changed")
        failures = {i for i,row in enumerate(tables) if projected(row, positions) not in images}
        require(failures <= rejected, "A factor excludes a certified term operation")
        cuts.append(failures)

    active = set.union(set(), *cuts)
    to_explain = active & dev
    chosen = []
    while to_explain and len(chosen) < E2["parameters"]["portfolio_cap"]:
        idx = min(range(len(cuts)), key=lambda i: (-len(to_explain.intersection(cuts[i])), i))
        chosen.append(idx)
        to_explain -= cuts[idx]
    require(factor["selected"] == chosen, "Compact rules did not follow the native development-only policy")
    for i in chosen:
        positions = [key[j] for j in scope[i]]
        require(mask_for(k, local_closure(k, primitive, grid, positions)) ==
                factor["rules"][i]["observations"], "Primitive-only compact rule construction failed")

    compact = set.union(set(), *(cuts[j] for j in chosen))
    summary = {}
    first_example = None
    for name, ids in (("development", dev), ("holdout", hold)):
        shown = factor["scopes"][name]
        first = [[i, next(j for j,c in enumerate(cuts) if i in c)] for i in sorted(ids & active)]
        require(shown == {"ids": sorted(ids), "full_rejections": sorted(ids & active),
                          "compact_rejections": sorted(ids & compact), "first_failed_rule": first},
                "Factor rejection evidence changed")
        if first_example is None and first:
            row, index = first[0]
            positions = [key[j] for j in scope[index]]
            first_example = {"candidate": row, "rule": index, "coordinates": positions,
                             "observed": list(projected(tables[row], positions))}
        summary[name] = {}
        for label, values in (("joint_exclusions", rejected), ("all_factors", active),
                              ("compact_factors", compact), ("factor_residual", rejected-active)):
            subset = ids & values
            summary[name][label] = {"tables": len(subset), "orbits": len({orbit[i] for i in subset})}
    require(factor["example"] == first_example, "Portable obstruction example changed")
    completions = None
    if first_example is not None:
        relation = local_closure(k, primitive, grid, first_example["coordinates"])
        observed = tuple(first_example["observed"])
        require(observed not in relation, "Obstruction is realizable in its primitive subpower")
        completions = []
        for omitted in range(width):
            witnesses = sorted(row for row in relation if
                               row[:omitted] + row[omitted+1:] ==
                               observed[:omitted] + observed[omitted+1:])
            require(bool(witnesses), "A proper projection contradicts the certified lower-width result")
            completions.append(list(witnesses[0]))
    return {"rules": len(cuts), "rules_with_exclusions": sum(bool(x) for x in cuts),
            "selected": chosen, "scopes": summary, "timings": factor_record["timings"],
            "catalogue_bytes": json_bytes(factor["rules"]),
            "compact_bytes": json_bytes([factor["rules"][i] for i in chosen]),
            "example": first_example, "example_proper_view_witnesses": completions,
            "residual_ids": sorted(rejected - active)}


def check_symmetry(k, primitive, grid, tables, parent, factors, symmetry):
    arity = len(grid[0])
    pos = {row: i for i, row in enumerate(grid)}
    perms = list(permutations(range(arity)))
    require([list(p) for p in perms] == symmetry["permutations"], "Renaming inventory changed")
    addresses = [[pos[tuple(row[i] for i in p)] for row in grid] for p in perms]
    groups = {}
    codes = []
    for row in tables:
        code = orbit_code(k, arity, row)
        codes.append(code)
        groups.setdefault(code, set()).add(row)
    for code, group in groups.items():
        representative = tuple(bytes.fromhex(code))
        require(group == {projected(representative, address) for address in addresses},
                "The candidate family is not closed under argument permutations")

    rules, chosen = factors["rules"], factors["selected"]
    key = parent["context"]
    closed = {}
    for rid in chosen:
        coords = [key[j] for j in rules[rid]["columns"]]
        relation = local_closure(k, primitive, grid, coords)
        closed[str(rid)] = {"coordinates": coords, "states": len(relation),
                            "compositions": len(relation)**2, "mask": mask_for(k, relation)}
    require(closed == symmetry["regenerated"], "Compact recompilation changed")

    rejected = set(parent["verdicts"]["rejected"])
    result = {}
    for mode in ("full", "compact"):
        original = set().union(*(set(s[f"{mode}_rejections"]) for s in factors["scopes"].values()))
        touched = {codes[i] for i in original}
        expected = {i for i, code in enumerate(codes) if code in touched}
        witnessed = symmetry[mode]
        require(expected <= rejected and [x[0] for x in witnessed] == sorted(expected),
                "Lifted exclusion set disagrees with the independent orbit closure")
        for idx, (rid, orientation, observation) in witnessed:
            require(0 <= rid < len(rules) and 0 <= orientation < len(perms),
                    "Malformed transport witness")
            require(mode != "compact" or rid in chosen, "Proof used an unselected rule")
            positions = [addresses[orientation][key[j]] for j in rules[rid]["columns"]]
            point = projected(tables[idx], positions)
            require(list(point) == observation and
                    not (int(rules[rid]["observations"], 16) & int(mask_for(k, [point]), 16)),
                    "Lifted obstruction did not replay")
        by_scope = {}
        for name, scope in factors["scopes"].items():
            ids = set(scope["ids"])
            by_scope[name] = {
                "excluded": len(ids & expected),
                "excluded_orbits": len({codes[i] for i in ids & expected}),
                "additional": len(ids & (expected - original)),
                "unresolved_gap": len(ids & (rejected - expected)),
            }
        result[mode] = {"scopes": by_scope, "excluded": len(expected),
                        "additional": len(expected-original), "residual_ids": sorted(rejected-expected)}
    return {**result, "regenerated": closed, "timings": symmetry["timings"],
            "distinct_compact_relations": len({row["mask"] for row in closed.values()}),
            "compiled_compact_bytes": json_bytes([row for row in closed.values()])}


def timing_report(learner, controls):
    budget = E1["parameters"]["budget_cpu_ns"]
    result = {}
    for clock in ("cpu_ns", "wall_ns"):
        def total(samples, skip=()):
            return [sum(stage[clock] for name, stage in t.items() if name not in skip) for t in samples]
        active_times = learner["active"]["timings"]
        warm = total(active_times, ("prefix_diagnostic",))
        cold = total(controls["cold_recomputation"]["timings"])
        times = {
            "active_warm": warm,
            "active_cold_charged": [x+y for x,y in zip(warm,cold,strict=True)],
            "active_with_prefix_diagnostic": total(active_times),
            "active_context_only": [x["context_selection"][clock] for x in active_times],
            "active_subpower_only": [x["subpower"][clock] for x in active_times],
            "active_validate_and_decode_ids": [x["validate_decode"][clock] for x in active_times],
            "direct": total(controls["direct"]["timings"]),
            "cold_source_recomputation": cold,
        }
        for seed, arms in learner["fixed"].items():
            for mode, record in arms.items():
                times[f"fixed_{seed}_{mode}"] = total(record["timings"], ("prefix_diagnostic",))
        result[clock] = {name: {"median": median(samples), "min": min(samples), "max": max(samples)}
                         for name,samples in times.items()}
        if clock == "cpu_ns":
            result["within_cpu_budget"] = {name: sum(t <= budget for t in samples)
                                           for name,samples in times.items()}
    return result


def report(raw, controls, symmetry=None):
    start, wall = process_time_ns(), perf_counter_ns()
    k, operations = make_prims(WORLD)
    name, rank, native = operations[0]
    require(len(operations) == 1 and rank == 2, f"Wrong primitive contract for {name}")
    primitive = tuple(x for row in native for x in row)
    n = E1["parameters"]["arity"]
    limit = E1["parameters"]["state_cap"]
    grid = list(product(range(k), repeat=n))
    earlier, _ = inherited()
    true3, layers3 = scalar_closure(k, [(rank,primitive)], 3, limit)
    check_closure(k, [(rank,primitive)], earlier, true3, layers3)
    _, candidate_map = reconstruct(k, [row["table"] for row in earlier["operators"]])
    tables = sorted(candidate_map)
    termset, layers = scalar_closure(k, [(rank,primitive)], n, limit)
    require(termset <= candidate_map.keys(), "Complete term set did not lie within the candidates")
    active = raw["active"]["raw"]
    assessment = check_arm(k, primitive, grid, tables, termset, active, True)
    require(len(active["verdicts"]["accepted"]) == len(termset) and not active["verdicts"]["unresolved"],
            "Joint certificate did not characterize the entire scope")
    fixed = {}
    require(sorted(raw["fixed"]) == sorted(map(str,E1["parameters"]["uniform_seeds"])),
            "The uniform control seed set changed")
    for seed, modes in raw["fixed"].items():
        fixed[seed] = {}
        for mode, run in modes.items():
            require(mode in ("matched_width", "injective"), "Unknown fixed control")
            if mode == "matched_width":
                require(len(run["raw"]["context"]) == len(active["context"]), "Fixed control width differs")
            fixed[seed][mode] = check_arm(k, primitive, grid, tables, termset, run["raw"], True, int(seed))
    direct = check_arm(k, primitive, grid, tables, termset, controls["direct"]["raw"])
    require(direct["width"] == len(grid), "Direct control did not operate on the full domain")
    summary = {"source": {"ternary_tables": len(true3), "candidate_tables": len(tables),
                          "full_term_tables": len(termset), "full_closure_layers": layers,
                          "dense_candidate_cells": sum(map(len,tables))},
               "active": assessment, "key": active["context"], "prefix": active["prefix"],
               "fixed": fixed, "direct": direct,
               "factor": check_factors(k, primitive, grid, tables, termset, active, raw["factor"]),
               "timings": timing_report(raw, controls)}
    if symmetry is not None:
        summary["symmetry"] = check_symmetry(k, primitive, grid, tables, active,
                                              raw["factor"]["raw"], symmetry)
    summary["assessment"] = {"cpu_ns": process_time_ns()-start, "wall_ns": perf_counter_ns()-wall}
    return summary


def archived(path):
    names = ["learner.json", "controls.json"]
    with ZipFile(path) as archive:
        if "symmetry.json" in archive.namelist():
            names.append("symmetry.json")
        require(sorted(archive.namelist()) == sorted(names) and archive.testzip() is None,
                "Malformed FKC-017 archive")
        return [json.loads(archive.read(name)) for name in names]


def verify():
    r = PHASE/"results"
    for line in (r/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        require(sha256((r/name).read_bytes()).hexdigest() == digest, f"Checksum mismatch for {name}")
    reference = json.loads((r/"summary.json").read_bytes())
    computed = report(*archived(r/"run.zip"))
    reference.pop("assessment")
    computed.pop("assessment")
    require(json.loads(json.dumps(computed)) == reference, "Registered readout changed")
    print("Verified artifact hashes, full closures, term derivations, context choices, verdicts and factor rules.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.archive is None:
        verify()
    else:
        dump(args.out, report(*archived(args.archive)))
