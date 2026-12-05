"""Scalar replay of the FKC-019 construction and a separate closure assessment."""
import argparse
from collections import Counter
from functools import reduce
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from operator import and_, or_
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns, process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc016.verify import require
from fkc018.source import E1 as PRIOR, E2 as WITNESSES, PHASE as FKC018, WORLD
from fkc018.source import inherited as inherited_recipes
from fkc018.verify import (check_direct, check_sampling, coding, ids, json_bytes, multiply,
                           packing, scalar_closure, scalar_grammar, source_groups, term_witnesses)

from .source import E1, E2, PHASE, inherited


class ScalarModel:
    def __init__(self, k, grid, primitive, domains):
        self.full = (1 << len(grid))-1
        self.matrix = multiply(k, primitive, grid)
        self.domains = [packing(d) for d in domains]
        self.maps = [[coding((row[i] for i in p), k) for row in grid]
                     for p in permutations(range(len(grid[0])))]

    def orbit(self, bits):
        points = ids(bits)
        return min(packing(mapping[i] for i in points) for mapping in self.maps)

    def translated(self, bits):
        points = ids(bits)
        variants = {}
        for j, mapping in enumerate(self.maps):
            variants.setdefault(packing(mapping[i] for i in points), j)
        return variants

    def hull(self, seed):
        return reduce(and_, (m for m in self.domains if seed | m == m), self.full)

    def certify(self, seed, cap=None):
        current = self.hull(seed)
        initial = current
        transcript, tested = [], 0
        while True:
            models = sorted(ids(current))
            if cap is not None and tested + len(models)**2 > cap:
                return {"initial": format(initial, "x"), "mask": None,
                        "primitive_pairs": tested, "counterexamples": transcript}
            images = set()
            witness = None
            for i in models:
                for j in models:
                    outcome = self.matrix[i][j]
                    images.add(outcome)
                    if witness is None and not (current & (1 << outcome)):
                        witness = [i, j, outcome]
            tested += len(models)**2
            if witness is None:
                return {"initial": format(initial, "x"), "mask": format(current, "x"),
                        "primitive_pairs": tested, "counterexamples": transcript}
            current = self.hull(current | packing(images))
            transcript.append({"pair_and_output": witness, "next": format(current, "x")})


def reference_banks(engine, clauses, old, sources, k, grid):
    catalogue = {q for c in old["rules"] for q in engine.translated(int(c["mask"],16))}
    origin = {packing(rows) for relations in source_groups(sources, grid, k).values() for rows in relations}
    primitive = {engine.domains[int(i)] for i in clauses["primitive_rules"]}
    all_models = catalogue | origin | primitive
    return all_models, {engine.orbit(t) for t in all_models}, {engine.orbit(t) for t in catalogue}


def verify_trace(engine, prior, seed, recursive, native, bank, bank_orbits, catalogue_orbits):
    conf = E1["parameters"]
    start = Random(seed).sample(range(len(prior)), conf["founders"])
    sampler = Random(seed)
    stock = [{"mask": prior[i]["mask"], "archive_id": i, "depth": 0} for i in start]
    states = [int(v["mask"],16) for v in stock]
    for row in states:
        require(engine.certify(row)["mask"] == format(row, "x"), "A founder is not a fixed point")
    seen = {engine.orbit(x) for x in states}
    visited = set()
    inspected, ledger = 0, []
    stop = "proposal_cap"
    for _ in range(conf["proposal_cap"]):
        count = len(stock) if recursive else len(start)
        # Construct eligible pairs from model-set containment, independently of learner search.
        sets = list(map(ids, states[:count]))
        pool = [(i,j) for i,j in combinations(range(count), 2) if (i,j) not in visited
                and sets[i] & sets[j] and not (sets[i] <= sets[j] or sets[j] <= sets[i])]
        if not pool:
            stop = "no_eligible_pairs"
            break
        left, right = sampler.choice(pool)
        visited.add((left, right))
        a, b = states[left], states[right]
        upper = engine.certify(a | b, conf["primitive_pair_cap"]-inspected)
        inspected += upper["primitive_pairs"]
        event = {"parents": [left, right], "join_proof": upper, "outputs": {}}
        ledger.append(event)
        if upper["mask"] is None:
            stop = "primitive_pair_cap"
            break
        for rule, child in (("meet", a & b), ("join", int(upper["mask"],16))):
            orbit = engine.orbit(child)
            if child in (0, engine.full):
                event["outputs"][rule] = {"disposition": "trivial"}
            elif orbit in seen:
                event["outputs"][rule] = {"disposition": "known"}
            else:
                event["outputs"][rule] = {"disposition": "retained", "id": len(stock)}
                depth = max(stock[left]["depth"],stock[right]["depth"])+1
                stock.append({"mask": format(child,"x"), "parents": [left,right], "kind": rule, "depth": depth})
                states.append(child)
                seen.add(orbit)

    replay = {"theories": stock, "ledger": ledger, "stop": stop, "primitive_pairs": inspected}
    require(replay == native, "Seed selection, proof replay, or recursive lineage differed")
    depths, size = Counter(), Counter()
    off_catalogue, off_bank, nonflat = set(), set(), set()
    example = None
    for i, (x, theory) in enumerate(zip(states[len(start):], stock[len(start):], strict=True), len(start)):
        key = engine.orbit(x)
        d = theory["depth"]
        depths[d] += 1
        size[x.bit_count()] += 1
        if key not in catalogue_orbits:
            off_catalogue.add(key)
        if key not in bank_orbits:
            off_bank.add(key)
            found_in_meet = reduce(and_, (m for m in bank if m & x == x), engine.full)
            joined_seeds = reduce(or_, (m for m in bank if m | x == x), 0)
            found_in_join = engine.certify(joined_seeds)["mask"]
            if found_in_meet != x and int(found_in_join,16) != x:
                nonflat.add(key)
                if example is None:
                    example = {"id": i, **theory, "models": x.bit_count(),
                               "largest_flat_join": found_in_join,
                               "smallest_flat_meet": format(found_in_meet,"x")}
    result = {"proposals": len(ledger), "stop": stop, "types_learned": len(stock)-len(start),
              "by_depth": dict(sorted(depths.items())), "model_size_counts": dict(sorted(size.items())),
              "beyond_compound_catalogue": len(off_catalogue), "beyond_reference_bank": len(off_bank),
              "neither_flat_join_nor_meet": len(nonflat),
              "nonflat_example": example,
              "counterexample_steps": sum(len(row["join_proof"]["counterexamples"]) for row in ledger),
              "primitive_pairs": inspected,
              "model_mask_payload_bytes": json_bytes([r["mask"] for r in stock]),
              "provenance_payload_bytes": json_bytes([{k:v for k,v in r.items() if k != "mask"} for r in stock])}
    return result, off_catalogue, off_bank, nonflat


def clause_bound(engine, seed, rule_ids):
    upper = engine.full
    explanations = []
    for i in rule_ids:
        model = engine.domains[i]
        if seed & model == seed and upper & model != upper:
            upper &= model
            explanations.append(i)
    return {"mask": format(upper,"x"), "explaining_rules": explanations}


def bank_bound(seed, upper, stock):
    contributors = []
    for j, oriented in enumerate(stock):
        for model, pos in oriented.items():
            if seed & model == seed and upper & model != upper:
                upper &= model
                contributors.append([j,pos])
    return {"mask": format(upper,"x"), "explaining_compounds": contributors}


def use_report(raw, direct, engine, precursor, old, recipes, k, width, reference_orbits, nonflat):
    check_sampling(k, width, raw["cases"], recipes, E2["parameters"], precursor["cases"] + old["cases"])
    shared = list(map(int, precursor["theory"]["shared_rules"]))
    primitive = list(map(int, precursor["theory"]["primitive_rules"]))
    proof_nodes = recipes["proofs"][:WITNESSES["parameters"]["recipe_nodes"]]
    theories = {"catalogue": old["rules"]}
    for lineage, arms in raw["construction"].items():
        theories[f"{lineage}_founders"] = arms["frozen"]["theories"][:E1["parameters"]["founders"]]
        theories.update({f"{lineage}_{arm}": v["theories"] for arm,v in arms.items()})
    oriented = {label: [engine.translated(int(row["mask"],16)) for row in v] for label,v in theories.items()}
    certified_nonflat = {label: {i for i,row in enumerate(v) if engine.orbit(int(row["mask"],16)) in nonflat}
                         for label,v in theories.items() if label != "catalogue"}

    measurements, case_info = {}, []
    eligible = {arm: set() for arm in certified_nonflat}
    tighten_founders = {arm: set() for arm in certified_nonflat}
    useful_nonflat = {arm: set() for arm in certified_nonflat}
    for j, (case, reference) in enumerate(zip(raw["cases"], direct["raw"], strict=True)):
        ordered = [coding(row,k) for row in case["basis"]]
        seed = packing(ordered)
        real_set = scalar_closure(ordered, engine.matrix)
        real = packing(real_set)
        fresh = engine.orbit(real) not in reference_orbits
        check_direct(reference, real_set, ordered, engine.matrix, k)
        witnesses = term_witnesses(proof_nodes, ordered, engine.matrix)
        lower = packing(witnesses)
        case_info.append({"global_novel_type": fresh, "rank": case["rank"],
                          "actual": len(real_set), "witnessed": len(witnesses)})
        require(lower & real == lower and raw["lower"][j] ==
                {"mask": format(lower,"x"), "witnesses": [list(x) for x in sorted(witnesses.items())]},
                "Positive witness trace differed")
        base = clause_bound(engine, seed, shared)
        base_bits = int(base["mask"],16)
        arms = {"shared": base, "primitive": clause_bound(engine, seed, primitive),
                "demand": engine.certify(seed),
                **{label: bank_bound(seed,base_bits,b) for label,b in oriented.items()}}
        require(set(arms) == set(raw["upper"]) == set(raw["certificates"]), "Unexpected use cohort")
        for label, upper in arms.items():
            require(upper == raw["upper"][label][j], f"{label} upper proof changed")
            bits = int(upper["mask"],16)
            require(real & bits == real, f"{label} excludes a reachable state")
            exact = bits == lower
            remaining = (bits & ~lower).bit_count()
            require(raw["certificates"][label][j] == {"exact": exact, "unresolved": remaining},
                    "Certificate status disagreement")
            row = {"upper_exact": bits == real, "certified_exact": exact,
                   "excess": (bits & ~real).bit_count(), "unresolved": remaining}
            if label in theories and label != "catalogue":
                derived = upper["explaining_compounds"]
                row["derived_marginal"] = sum(i >= E1["parameters"]["founders"] for i,_ in derived)
                row["nonflat_marginal"] = sum(i in certified_nonflat[label] for i,_ in derived)
                founders = arms[label.split("_", 1)[0] + "_founders"]
                frontier = int(founders["mask"],16)
                for i, variants in enumerate(oriented[label]):
                    if i < E1["parameters"]["founders"]:
                        continue
                    applicable = [m for m in variants if m & seed == seed]
                    if applicable:
                        eligible[label].add(i)
                    if any(m & frontier != frontier for m in applicable):
                        tighten_founders[label].add(i)
                        if i in certified_nonflat[label]:
                            useful_nonflat[label].add(i)
            measurements.setdefault(label,[]).append(row)

    summary = {}
    for label, per_case in measurements.items():
        summary[label] = {key: sum(d[key] for d in per_case) for key in per_case[0]}
        summary[label]["exact_novel_types"] = sum(row["certified_exact"] and info["global_novel_type"]
                                                 for row,info in zip(per_case,case_info,strict=True))
        if label in eligible:
            summary[label].update({"derived_types_applicable": len(eligible[label]),
                                   "derived_types_improving_founders": len(tighten_founders[label]),
                                   "nonflat_types_improving_founders": len(useful_nonflat[label])})

    pairs = {}
    for seed in raw["construction"]:
        a, b = measurements[f"{seed}_recursive"], measurements[f"{seed}_frozen"]
        parents = measurements[f"{seed}_founders"]
        pairs[seed] = {"recursive_gain_over_frozen": sum(x["certified_exact"] and not y["certified_exact"]
                                                       for x,y in zip(a,b,strict=True)),
                       "recursive_loss_vs_frozen": sum(y["certified_exact"] and not x["certified_exact"]
                                                      for x,y in zip(a,b,strict=True)),
                       "recursive_fewer_unresolved": sum(x["unresolved"] < y["unresolved"] for x,y in zip(a,b,strict=True)),
                       "recursive_more_unresolved": sum(x["unresolved"] > y["unresolved"] for x,y in zip(a,b,strict=True)),
                       "recursive_improves_founders": sum(x["unresolved"] < y["unresolved"]
                                                        for x,y in zip(a,parents,strict=True)),
                       "frozen_improves_founders": sum(x["unresolved"] < y["unresolved"]
                                                     for x,y in zip(b,parents,strict=True))}
    return {"cases": len(case_info), "novel_cases": sum(c["global_novel_type"] for c in case_info),
            "actual": sum(c["actual"] for c in case_info), "witnessed": sum(c["witnessed"] for c in case_info),
            "arms": summary, "paired": pairs,
            "catalogue_mask_bytes": json_bytes([row["mask"] for row in old["rules"]]),
            "catalogue_oriented_mask_bytes": json_bytes([format(value,"x")
                                                        for row in oriented["catalogue"] for value in row]),
            "demand_pairs": sum(x["primitive_pairs"] for x in raw["upper"]["demand"]),
            "demand_counterexample_steps": sum(len(x["counterexamples"]) for x in raw["upper"]["demand"])}


def timing(raw, direct):
    previous = json.loads((FKC018/"results/summary.json").read_bytes())["compounds"]["timing"]
    output = {}
    for clock in ("cpu_ns", "wall_ns"):
        measured = raw["timing"]
        t = {name: values[clock] for name,values in measured.items()}
        demand = [row["demand_hull"][clock] for row in raw["demand_timing"]]
        exact = [row["exact_closures"][clock] for row in direct["timing"]]
        fixed = t["fixed_constructor"] + t["authenticate_theories"] + t["authenticate_recipes"]
        cost = t["positive_witness_reuse"] + t["shared_clauses"]
        output[clock] = {"stage": t, "demand": statistics(demand), "direct": statistics(exact),
                         "demand_with_witnesses": median(demand) + t["positive_witness_reuse"],
                         "demand_build_and_use_including_sampling": median(demand) + fixed +
                                  t["positive_witness_reuse"] + t["fresh_experiences"],
                         "primitive_exact_including_sampling": median(exact) + t["fresh_experiences"],
                         "prior_full_cold_acquisition": previous[clock]["cold_charged"],
                         "lineage_totals": {f"{seed}_{arm}": fixed + cost + t["fresh_experiences"] +
                                           t[f"discover_{seed}_{arm}"] + t[f"infer_{seed}_{arm}"]
                                           for seed in raw["construction"] for arm in ("recursive","frozen")}}
    return output


def statistics(samples):
    return {"median": median(samples), "min": min(samples), "max": max(samples)}


def report(raw, direct):
    cpu, elapsed = process_time_ns(), perf_counter_ns()
    previous, compounds = inherited()
    recipes = inherited_recipes()
    k, prims = make_prims(WORLD)
    require(len(prims) == 1 and prims[0][1] == 2, "Wrong source algebra")
    primitive = [x for line in prims[0][2] for x in line]
    width = PRIOR["parameters"]["tuple_width"]
    grid = list(product(range(k), repeat=width))
    domains, syntax = scalar_grammar(k, width, grid)
    require(previous["theory"]["formulas"] == [{"literals": list(s), "mask": format(packing(m),"x")}
                                               for s,m in zip(syntax,domains,strict=True)],
            "The fixed clause grammar differs from its inherited representation")
    engine = ScalarModel(k, grid, primitive, domains)
    bank, bank_orbits, catalogue_orbits = reference_banks(engine, previous["theory"], compounds, recipes, k, grid)
    lines = {}
    totals = {arm: [set(),set(),set()] for arm in ("frozen","recursive")}
    for seed in E1["parameters"]["seeds"]:
        lines[str(seed)] = {}
        for arm in ("frozen","recursive"):
            line, *types = verify_trace(engine, compounds["rules"], seed, arm == "recursive",
                                        raw["construction"][str(seed)][arm], bank, bank_orbits, catalogue_orbits)
            lines[str(seed)][arm] = line
            for accumulator, values in zip(totals[arm],types,strict=True):
                accumulator.update(values)
    transfer = use_report(raw, direct, engine, previous, compounds, recipes, k, width, bank_orbits,
                          totals["recursive"][2])
    summary = {"reference": {"oriented_models": len(bank), "orbits": len(bank_orbits),
                             "compound_orbits": len(catalogue_orbits)},
               "construction": lines,
               "distinct_across_lineages": {
                   arm: dict(zip(("beyond_compound_catalogue","beyond_reference_bank","nonflat"), map(len,sets)))
                   for arm,sets in totals.items()},
               "transfer": transfer, "timings": timing(raw, direct)}
    summary["assessment"] = {"cpu_ns": process_time_ns()-cpu, "wall_ns": perf_counter_ns()-elapsed}
    return summary


def archive_entries(path):
    names = ["learner.json","controls.json"]
    with ZipFile(path) as data:
        require(sorted(data.namelist()) == sorted(names) and data.testzip() is None, "Run archive malformed")
        return [json.loads(data.read(name)) for name in names]


def verify():
    data = PHASE/"results"
    for line in (data/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        require(sha256((data/name).read_bytes()).hexdigest() == digest, f"Checksum failed for {name}")
    computed = report(*archive_entries(data/"run.zip"))
    stored = json.loads((data/"summary.json").read_bytes())
    computed.pop("assessment")
    stored.pop("assessment")
    require(json.loads(json.dumps(computed)) == stored, "Research readout differed")
    print("Verified recursive lineages, nonflattenability, demand proofs, exact fresh closure and checksums.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.archive is None:
        verify()
    else:
        dump(args.out, report(*archive_entries(args.archive)))
