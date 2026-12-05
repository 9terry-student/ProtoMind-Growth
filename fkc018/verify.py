"""Independent scalar verification of FKC-018 clauses, certificates and transfer."""
import argparse
from collections import defaultdict
from functools import reduce
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from operator import and_
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns, process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc016.verify import require

from .source import E1, E2, PHASE, WORLD, inherited


def ids(bits):
    return frozenset(i for i in range(bits.bit_length()) if (bits >> i) & 1)


def packing(values):
    return sum(1 << i for i in set(values))


def coding(row, k):
    position = 0
    for value in row:
        position = k*position + value
    return position


def permutations_of_relation(relation, grid, k):
    return {packing(coding((grid[i][j] for j in p), k) for i in relation)
            for p in permutations(range(len(grid[0])))}


def source_groups(old, grid, k):
    groups = {}
    for text in {row["observations"] for row in old["rules"]}:
        translated = permutations_of_relation(ids(int(text, 16)), grid, k)
        groups[min(translated)] = [ids(n) for n in translated]
    return dict(sorted(groups.items()))


def atom_specs(k, width):
    values = [(i, False, j) for i in range(width) for j in range(k)]
    peers = [(i, True, j) for i in range(width) for j in range(i+1, width)]
    return values + peers


def formula_text(clause, k, width):
    specs = atom_specs(k, width)
    return " or ".join(f"x{i+1}{' != ' if lit % 2 else ' = '}"
                       f"{'x'+str(j+1) if use_peer else j}"
                       for lit in clause for i,use_peer,j in [specs[lit//2]])


def scalar_grammar(k, width, grid):
    senses = set(range(len(grid)))
    tests = []
    for i, is_peer, j in atom_specs(k, width):
        support = {index for index, x in enumerate(grid) if x[i] == (x[j] if is_peer else j)}
        tests.extend((support, senses - support))
    seen = {}
    for size in range(1, E1["parameters"]["max_literals"]+1):
        for syntax in combinations(range(len(tests)), size):
            admitted = frozenset().union(*(tests[lit] for lit in syntax))
            if admitted and admitted != senses:
                seen.setdefault(admitted, syntax)
    return list(seen), list(seen.values())


def multiply(k, primitive, grid):
    return [[coding((primitive[k*x+y] for x,y in zip(p,q)), k) for q in grid] for p in grid]


def is_closed(domain, multiplication):
    return all(multiplication[x][y] in domain for x in domain for y in domain)


def check_theory(raw, old, groups, grid, k, multiplication):
    stored = raw["theory"]
    domains, syntaxes = scalar_grammar(k, len(grid[0]), grid)
    expected = [{"literals": list(forms), "mask": format(packing(values), "x")}
                for values, forms in zip(domains, syntaxes, strict=True)]
    require(stored["formulas"] == expected, "Formula grammar or semantic deduplication disagrees")
    require(stored["source_types"] == [format(x, "x") for x in groups], "Source relation quotient changed")
    support = []
    closed = {}
    for i, model in enumerate(domains):
        supporting = [j for j, variants in enumerate(groups.values()) if any(r <= model for r in variants)]
        support.append(supporting)
        if is_closed(model, multiplication):
            closed[str(i)] = {"models": len(model), "checked_pairs": len(model)**2}
    threshold = E1["parameters"]["min_distinct_source_types"]
    shared = {rid: proof for rid, proof in closed.items() if len(support[int(rid)]) >= threshold}
    require(stored["primitive_rules"] == closed and stored["shared_rules"] == shared,
            "A theory lacks registered source support or primitive closure")
    require(stored["support"] == {i: support[int(i)] for i in shared} and
            stored["support_passed"] == sum(len(s) >= threshold for s in support),
            "Source support counts changed")

    anchor = ids(old["anchor"])
    expected_anchor = {}
    for study, rule_ids in (("syntax", range(len(domains))),
                            ("primitive", map(int, closed)), ("shared", map(int, shared))):
        eligible = {i for i in rule_ids if anchor <= domains[i]}
        admissible = set(range(len(grid)))
        chosen = []
        while eligible:
            best = min(eligible, key=lambda i: (-len(admissible - domains[i]), i))
            narrowed = admissible & domains[best]
            if narrowed == admissible:
                break
            admissible = narrowed
            chosen.append(best)
            eligible.remove(best)
        expected_anchor[study] = {"mask": format(packing(admissible), "x"), "rules": chosen,
                                  "excess": len(admissible - anchor)}
    require(expected_anchor == raw["anchor"], "Unconstrained or inductive anchor description changed")
    anchor_report = {
        name: {**bound, "admitted": len(ids(int(bound["mask"], 16))),
               "compound_is_closed": is_closed(ids(int(bound["mask"], 16)), multiplication),
               "clauses": [formula_text(syntaxes[i], k, len(grid[0])) for i in bound["rules"]],
               "individually_closed": sum(str(i) in closed for i in bound["rules"])}
        for name, bound in expected_anchor.items()
    }
    return domains, syntaxes, anchor_report


def basis_at(k, rank, positions):
    grid = list(product(range(k), repeat=rank))
    return [list(row) for row in zip(*(grid[i] for i in positions), strict=True)]


def signature(rows):
    cols = sorted(set(permutations(zip(*rows, strict=True))))
    return min(tuple(sorted(zip(*axis, strict=True))) for axis in cols)


def check_sampling(k, width, cases, old, parameters, excluded=()):
    old_basis = {signature(basis_at(k, 4, [old["context"][i] for i in row["columns"]]))
                 for row in old["rules"]}
    expected = []
    for rank_text, seed in parameters["seeds"].items():
        rank = int(rank_text)
        rng = Random(seed)
        visited = {signature(c["basis"]) for c in excluded if c["rank"] == rank}
        if rank == 4:
            visited.update(old_basis)
        count = 0
        for _ in range(parameters["sample_attempt_cap"]):
            pos = sorted(rng.sample(range(k**rank), width))
            basis = basis_at(k, rank, pos)
            key = signature(basis)
            if key in visited:
                continue
            visited.add(key)
            expected.append({"rank": rank, "positions": pos, "basis": basis})
            count += 1
            if count == parameters["contexts_per_rank"]:
                break
        require(count == parameters["contexts_per_rank"], "Fresh cohort did not meet its registered size")
    require(cases == expected, "Fresh bases do not reproduce")


def scalar_closure(seed, multiplication):
    reached = set(seed)
    while True:
        after = reached | {multiplication[x][y] for x in reached for y in reached}
        if after == reached:
            return reached
        reached = after


def check_direct(control, scope, seed, multiplication, k):
    states = []
    for observed, expr in zip(control["states"], control["proofs"], strict=True):
        if isinstance(expr, int):
            result = seed[expr]
        else:
            x, y = expr
            require(0 <= x < len(states) and 0 <= y < len(states), "Invalid term DAG")
            result = multiplication[states[x]][states[y]]
        require(coding(observed, k) == result, "Incorrect primitive proof witness")
        states.append(result)
    require(set(states) == scope and len(states) == len(scope), "Exact baseline states changed")
    require(control["compositions"] == len(scope)**2, "Exact baseline composition accounting changed")


def term_witnesses(proof_nodes, seed, multiplication):
    reached = {}
    derived = []
    for i, node in enumerate(proof_nodes):
        if isinstance(node, int):
            result = seed[node % len(seed)]
        else:
            x, y = node
            result = multiplication[derived[x]][derived[y]]
        reached.setdefault(result, i)
        derived.append(result)
    return reached


def check_application(raw, controls, old, domains, groups, grid, k, multiplication):
    cases = raw["cases"]
    config = E2["parameters"]
    check_sampling(k, len(grid[0]), cases, old, config)
    complete = controls["direct"]["raw"]
    truth = []
    totals = defaultdict(list)
    reusable = defaultdict(set)
    proof_nodes = old["proofs"][:config["recipe_nodes"]]
    for j, (case, direct) in enumerate(zip(cases, complete, strict=True)):
        ordered = [coding(row,k) for row in case["basis"]]
        seeds = frozenset(ordered)
        real = scalar_closure(seeds, multiplication)
        check_direct(direct, real, ordered, multiplication, k)
        canonical = min(permutations_of_relation(real, grid, k))
        novel = canonical not in groups
        reached = term_witnesses(proof_nodes, ordered, multiplication)
        lower = frozenset(reached)
        expected_lower = {"mask": format(packing(lower), "x"), "witnesses": [list(x) for x in sorted(reached.items())]}
        require(expected_lower == raw["lower"][j] and lower <= real, "Archived recipe bound disagrees")

        by_arm = {}
        for name, stored in (("shared", "shared_rules"), ("primitive", "primitive_rules")):
            current = set(range(len(grid)))
            explanations = []
            for rid in map(int, raw["theory"][stored]):
                domain = domains[rid]
                if seeds <= domain and current - domain:
                    current &= domain
                    explanations.append(rid)
            require({"mask": format(packing(current), "x"), "explaining_rules": explanations} ==
                    raw[f"{name}_upper"][j], "Intensional inference changed")
            by_arm[name] = current
            if name == "shared" and novel:
                for rid in explanations:
                    reusable[rid].add(canonical)
        extensional = set(range(len(grid)))
        for domain in [v for group in groups.values() for v in group]:
            if seeds <= domain:
                extensional &= domain
        require(format(packing(extensional), "x") == raw["extensional_upper"][j],
                "Extensional comparison changed")
        by_arm["extensional"] = extensional
        shared = by_arm["shared"]
        require(raw["status"][j] == {"exact": shared == lower, "unresolved": len(shared-lower)},
                "The native two-sided certificate changed")
        require(all(real <= candidate for candidate in by_arm.values()), "An inferred upper bound is unsound")
        row = {"relation_type": format(canonical, "x"), "real": len(real), "lower": len(lower),
               "arms": {name: {"excluded": len(grid)-len(upper), "overhang": len(upper-real),
                               "unresolved": len(upper-lower), "exact_upper": upper == real,
                               "certified_exact": upper == lower}
                        for name,upper in by_arm.items()},
               "unseen_type": novel}
        truth.append(row)
        totals[str(case["rank"])].append(row)
        if novel:
            totals["novel"].append(row)
    return truth, {name: summarize(rows) for name, rows in totals.items()}, reusable


def independent_compounds(domains, groups, primitive_rules, grid, k, multiplication):
    """Rebuild the pair hulls by intersecting model sets, independently of synthesis."""
    gate = json.loads((PHASE/"registry/D1_COMPOUND_THEORIES.json").read_bytes())["parameters"]
    top = (1 << len(grid))-1
    catalogued = {r for v in groups.values() for r in v}
    original = list(map(ids, groups))
    masks = list(map(packing, domains))
    passing = [{i for i, p in enumerate(domains) if relation <= p} for relation in original]
    safe = set(primitive_rules)
    counts = {"pairs": 0, "incomparable": 0, "strictly_tighter": 0, "new_source_type": 0,
              "novel_orientations": 0, "certified_types": 0}
    expected = []
    orientations, orbits = set(), set()
    for left, right in combinations(range(len(original)), 2):
        counts["pairs"] += 1
        require(counts["pairs"] <= gate["pair_cap"], "Compound run exceeded its cap")
        a, b = original[left], original[right]
        if a <= b or b <= a:
            continue
        counts["incomparable"] += 1
        applicable = passing[left] & passing[right]
        joint = reduce(and_, (masks[i] for i in applicable), top)
        separate = reduce(and_, (masks[i] for i in applicable & safe), top)
        if joint == separate:
            continue
        counts["strictly_tighter"] += 1
        space = ids(joint)
        if space in catalogued:
            continue
        counts["new_source_type"] += 1
        if joint in orientations:
            continue
        orientations.add(joint)
        counts["novel_orientations"] += 1
        if not is_closed(space, multiplication):
            continue
        canonical = min(permutations_of_relation(space, grid, k))
        if canonical in orbits:
            continue
        orbits.add(canonical)
        allowed, selected = set(range(len(grid))), []
        while allowed != space:
            preferred = min(applicable, key=lambda i: (-len(allowed - domains[i]), i))
            reduced = allowed & domains[preferred]
            require(reduced != allowed, "A compound cannot be recovered from its clauses")
            allowed = reduced
            selected.append(preferred)
        expected.append({"pair": [left, right], "clauses": selected, "mask": format(joint, "x"),
                         "certificate": {"models": len(space), "checked_pairs": len(space)**2}})
    counts["certified_types"] = len(expected)
    return expected, counts


def check_compound_transfer(raw, controls, old, precursor, domains, groups, grid, k, multiplication):
    registry = json.loads((PHASE/"registry/D1_COMPOUND_THEORIES.json").read_bytes())
    width = len(grid[0])
    primitive_rules = list(map(int, precursor["theory"]["primitive_rules"]))
    shared_rules = list(map(int, precursor["theory"]["shared_rules"]))
    rules, count = independent_compounds(domains, groups, primitive_rules, grid, k, multiplication)
    require(raw["funnel"] == count and raw["rules"] == rules, "Compound proof inventory disagrees")
    check_sampling(k, width, raw["cases"], old, registry["parameters"], precursor["cases"])

    coordinates = list(permutations(range(width)))
    map_codes = [[coding((row[j] for j in p), k) for row in grid] for p in coordinates]
    remembered = []
    for rule in rules:
        pred = ids(int(rule["mask"], 16))
        permutations_by_content = {}
        for i, codes in enumerate(map_codes):
            permutations_by_content.setdefault(frozenset(codes[j] for j in pred), i)
        remembered.append(permutations_by_content)

    observations = []
    varied = defaultdict(set)
    transfers = defaultdict(int)
    proof_nodes = old["proofs"][:E2["parameters"]["recipe_nodes"]]
    for j, (case, direct) in enumerate(zip(raw["cases"], controls["raw"], strict=True)):
        input_codes = [coding(x, k) for x in case["basis"]]
        seeds = frozenset(input_codes)
        real = scalar_closure(seeds, multiplication)
        check_direct(direct, real, input_codes, multiplication, k)
        canonical = min(permutations_of_relation(real, grid, k))
        witness = term_witnesses(proof_nodes, input_codes, multiplication)
        lower = set(witness)
        require(lower <= real and raw["lower"][j] == {"mask": format(packing(lower), "x"),
                 "witnesses": [list(x) for x in sorted(witness.items())]}, "D1 proof reuse changed")
        arms = {}
        for label, rule_ids in (("shared", shared_rules), ("primitive", primitive_rules)):
            upper = set(range(len(grid)))
            reasons = []
            for rid in rule_ids:
                if seeds <= domains[rid] and upper - domains[rid]:
                    upper &= domains[rid]
                    reasons.append(rid)
            require(raw[f"{label}_upper"][j] == {"mask": format(packing(upper), "x"),
                                               "explaining_rules": reasons}, "D1 single clause bound changed")
            arms[label] = upper
        joint = arms["shared"].copy()
        proof = []
        for rule, variants in enumerate(remembered):
            for region, orientation in variants.items():
                if seeds <= region and joint - region:
                    joint &= region
                    proof.append([rule, orientation])
                    if canonical not in groups:
                        varied[rule].add(canonical)
        require(raw["compound_upper"][j] == {"mask": format(packing(joint), "x"),
                "explaining_compounds": proof} and raw["status"][j] ==
                {"exact": lower == joint, "unresolved": len(joint-lower)}, "D1 compound proof changed")
        arms["compound"] = joint
        require(all(real <= upper for upper in arms.values()), "D1 rejected a reachable tuple")
        primitive = arms["primitive"]
        transfers["counts_strictly_smaller"] += len(joint) < len(primitive)
        transfers["counts_equal"] += len(joint) == len(primitive)
        transfers["counts_strictly_larger"] += len(joint) > len(primitive)
        transfers["new_exact_against_primitive"] += joint == lower and primitive != lower
        transfers["lost_exact_against_primitive"] += joint != lower and primitive == lower
        observations.append({"rank": case["rank"], "unseen_type": canonical not in groups,
                             "lower": len(lower), "real": len(real),
                             "per_arm": {name: {"exact_certificate": upper == lower, "exact_upper": upper == real,
                                                "upper_excess": len(upper-real), "unresolved": len(upper-lower)}
                                         for name,upper in arms.items()}})

    by_scope = {}
    for scope, rows in (("all", observations),
                        ("novel", [r for r in observations if r["unseen_type"]]),
                        ("3", [r for r in observations if r["rank"] == 3]),
                        ("4", [r for r in observations if r["rank"] == 4])):
        by_scope[scope] = {"cases": len(rows), "real": sum(r["real"] for r in rows),
                           "lower": sum(r["lower"] for r in rows),
                           "arms": {a: {m: sum(r["per_arm"][a][m] for r in rows)
                                        for m in ("exact_certificate", "exact_upper", "upper_excess", "unresolved")}
                                    for a in ("shared", "primitive", "compound")}}
    timing = {c: {"total": sum(t[c] for t in raw["timing"].values()),
                  "direct_median": median(t["exact_closures"][c] for t in controls["timing"])}
              for c in ("cpu_ns", "wall_ns")}
    return {"counts": count, "transfer": by_scope, "paired_vs_primitive": dict(transfers),
            "reused_compounds": len(varied),
            "compounds_used_on_multiple_new_types": sum(len(types)>1 for types in varied.values()),
            "compact_formula_bytes": json_bytes([rule["clauses"] for rule in rules]),
            "cached_variant_masks": sum(len(orientations) for orientations in remembered),
            "cached_variant_mask_bytes": json_bytes([format(packing(domain), "x")
                                                     for variants in remembered for domain in variants]),
            "clause_counts": {"min": min(len(r["clauses"]) for r in rules),
                              "median": median(len(r["clauses"]) for r in rules),
                              "max": max(len(r["clauses"]) for r in rules)},
            "timing": timing, "detailed_timing": raw["timing"]}


def summarize(rows):
    per_arm = {}
    for arm in ("shared", "primitive", "extensional"):
        per_arm[arm] = {field: sum(row["arms"][arm][field] for row in rows)
                        for field in ("excluded", "overhang", "unresolved", "exact_upper", "certified_exact")}
    return {"cases": len(rows), "relation_types": len({row["relation_type"] for row in rows}),
            "cases_of_unseen_type": sum(r["unseen_type"] for r in rows),
            "actual_states": sum(row["real"] for row in rows),
            "witnessed_states": sum(row["lower"] for row in rows), "arms": per_arm}


def json_bytes(value):
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode())


def timings(learner, controls):
    path = {
        "shared_build": ("reopen_inherited", "source_types", "grammar", "operation_setup", "source_support",
                         "shared_certification"),
        "primitive_build": ("grammar", "operation_setup", "primitive_certification"),
        "shared_warm_use": ("shared_inference", "proof_reuse", "assemble_verdicts"),
        "primitive_upper_use": ("primitive_inference",),
        "extensional_upper_use": ("extensional_inference",),
        "fresh_experience_sampling": ("fresh_experiences",),
        "anchor_diagnostic": ("anchor_diagnostic",),
        "packaging_audit_records": ("package_theory",),
    }
    output = {}
    for clock in ("cpu_ns", "wall_ns"):
        values = {name: [sum(t[s][clock] for s in stages) for t in learner["timing"]]
                  for name,stages in path.items()}
        values["source_recomputation"] = [sum(s[clock] for s in t.values())
                                          for t in controls["cold_acquisition"]["timing"]]
        values["direct"] = [t["exact_closures"][clock] for t in controls["direct"]["timing"]]
        chain = ("shared_build", "shared_warm_use", "packaging_audit_records", "fresh_experience_sampling")
        values["learned_end_to_end"] = [sum(ts) for ts in zip(*(values[name] for name in chain), strict=True)]
        values["learned_cold_charged"] = [a+b for a,b in zip(values["learned_end_to_end"],
                                                          values["source_recomputation"], strict=True)]
        output[clock] = {name: {"median": median(times), "min": min(times), "max": max(times)}
                         for name,times in values.items()}
        if clock == "cpu_ns":
            budget = E2["parameters"]["budget_cpu_ns"]
            output["within_budget"] = {name: sum(t <= budget for t in ts) for name,ts in values.items()}
    return output


def report(learner, controls, compound=None, compound_controls=None):
    cpu, wall = process_time_ns(), perf_counter_ns()
    raw = learner["raw"]
    k, ops = make_prims(WORLD)
    require(len(ops) == 1 and ops[0][1] == 2, "Wrong primitive contract")
    primitive = [v for row in ops[0][2] for v in row]
    grid = list(product(range(k), repeat=E1["parameters"]["tuple_width"]))
    old = inherited()
    for name, expected in (("key", old["context"]), ("rules", old["rules"]), ("proofs", old["proofs"])):
        require(controls["cold_acquisition"]["raw"][name] == expected, "Cold source certificate changed")
    groups = source_groups(old, grid, k)
    matrix = multiply(k, primitive, grid)
    domains, syntax, anchor = check_theory(raw, old, groups, grid, k, matrix)
    cases, split, reusable = check_application(raw, controls, old, domains, groups, grid, k, matrix)
    shared = list(map(int, raw["theory"]["shared_rules"]))
    best = min(reusable, key=lambda i: (-len(reusable[i]), i)) if reusable else None
    output = {"source_types": len(groups), "grammar": len(domains),
              "support_passed": raw["theory"]["support_passed"],
              "shared_rules": len(shared), "all_primitive_rules": len(raw["theory"]["primitive_rules"]),
              "anchor": anchor, "transfer": {"all": summarize(cases), **split},
              "reuse": {"rules_on_unseen_types": len(reusable),
                        "rules_used_on_multiple_unseen_types": sum(len(v)>1 for v in reusable.values()),
                        "most_reused_example": None if best is None else {
                            "id": best, "formula": formula_text(syntax[best], k, len(grid[0])),
                            "source_types": len(raw["theory"]["support"][str(best)]),
                            "new_types": len(reusable[best])}},
              "storage": {"clause_syntax_bytes": json_bytes([syntax[i] for i in shared]),
                          "clause_compiled_mask_bytes": json_bytes([raw["theory"]["formulas"][i]["mask"] for i in shared]),
                          "oriented_source_masks_bytes": json_bytes(sorted({format(packing(v), "x")
                                                              for g in groups.values() for v in g})),
                          "source_recipe_prefix_bytes": json_bytes(old["proofs"][:E2["parameters"]["recipe_nodes"]])},
              "timings": timings(learner, controls)}
    if compound is not None:
        output["compounds"] = check_compound_transfer(compound, compound_controls, old, raw, domains, groups,
                                                      grid, k, matrix)
        for clock in ("cpu_ns", "wall_ns"):
            cost = output["compounds"]["timing"][clock]
            inherited_build = sum(output["timings"][clock][stage]["median"]
                                  for stage in ("shared_build", "source_recomputation"))
            primitive_certification = median(t["primitive_certification"][clock] for t in learner["timing"])
            cost["cold_charged"] = cost["total"] + inherited_build + primitive_certification
    output["assessment"] = {"cpu_ns": process_time_ns()-cpu, "wall_ns": perf_counter_ns()-wall}
    return output


def archives(path):
    with ZipFile(path) as file:
        names = ["learner.json", "controls.json"]
        if "compound.json" in file.namelist():
            names += ["compound.json", "compound_controls.json"]
        require(sorted(file.namelist()) == sorted(names) and file.testzip() is None, "Malformed research archive")
        return [json.loads(file.read(name)) for name in names]


def verify():
    path = PHASE/"results"
    for line in (path/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        checksum, name = line.split()
        require(sha256((path/name).read_bytes()).hexdigest() == checksum, f"Checksum mismatch for {name}")
    reference = json.loads((path/"summary.json").read_bytes())
    digest = report(*archives(path/"run.zip"))
    reference.pop("assessment")
    digest.pop("assessment")
    require(digest == reference, "Independent summary changed")
    print("Verified checksums, syntax, source support, induction, all fresh closures and joint certificates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.archive is None:
        verify()
    else:
        dump(args.out, report(*archives(args.archive)))
