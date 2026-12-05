"""Construct and test novel inductive conjunctions using native relations only."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from fkc004.lineage import dump
from fkc016.learner import measure

from .run import direct_bulk, setup
from .source import E1, PHASE, inherited
from .theory import certify, compact_bound, mask, members, operation_table, point_permutations, source_types
from .transfer import apply_theory, certificate_status, replay_recipes, sample, seed_mask


D1 = json.loads((PHASE/"registry/D1_COMPOUND_THEORIES.json").read_bytes())


def reindex(bits, maps):
    points = list(members(bits))
    return [mask(mapping[i] for i in points) for mapping in maps]


def synthesize(clauses, types, safe, k, width, operation, permutations):
    full = (1 << k**width) - 1
    inventory = {m for variants in types.values() for m in variants}
    canonical = list(types)
    excluded_by = [mask(i for i, rule in enumerate(clauses) if not (rule["mask"] >> row) & 1)
                   for row in range(k**width)]
    available = [mask(i for i, rule in enumerate(clauses) if not (rel & ~rule["mask"]))
                 for rel in canonical]
    known_safe = mask(safe)

    def hull(applicable):
        return mask(i for i, excluding in enumerate(excluded_by) if not excluding & applicable)

    counts = {"pairs": 0, "incomparable": 0, "strictly_tighter": 0, "new_source_type": 0,
              "novel_orientations": 0, "certified_types": 0}
    rules = []
    tested_models, admitted = set(), set()
    for left, right in combinations(range(len(canonical)), 2):
        counts["pairs"] += 1
        if counts["pairs"] > D1["parameters"]["pair_cap"]:
            raise ValueError("Registered source pair cap exhausted")
        a, b = canonical[left], canonical[right]
        union = a | b
        if union in (a, b):
            continue
        counts["incomparable"] += 1
        applicable = available[left] & available[right]
        candidate = hull(applicable)
        if candidate == hull(applicable & known_safe):
            continue
        counts["strictly_tighter"] += 1
        if candidate in inventory:
            continue
        counts["new_source_type"] += 1
        if candidate in tested_models:
            continue
        tested_models.add(candidate)
        counts["novel_orientations"] += 1
        proof = certify([{"mask": candidate}], [0], operation).get(0)
        if proof is None:
            continue
        orbit = min(reindex(candidate, permutations))
        if orbit in admitted:
            continue
        admitted.add(orbit)
        compiled = compact_bound(clauses, members(applicable), union, full)
        if int(compiled["mask"], 16) != candidate:
            raise ValueError("Compound witness failed to reconstruct its hull")
        rules.append({"pair": [left, right], "clauses": compiled["rules"],
                      "mask": compiled["mask"], "certificate": proof})
    counts["certified_types"] = len(rules)
    return rules, counts


def apply_compounds(k, width, rules, cases, shared, permutations):
    variants = []
    for i, rule in enumerate(rules):
        unique = {}
        for p, m in enumerate(reindex(int(rule["mask"], 16), permutations)):
            unique.setdefault(m, p)
        variants.extend((i, p, m) for m, p in unique.items())
    answers = []
    for case, precursor in zip(cases, shared, strict=True):
        seeds = seed_mask(case["basis"], k, width)
        upper = int(precursor["mask"], 16)
        contributors = []
        for i, p, model in variants:
            if not (seeds & ~model) and upper & ~model:
                upper &= model
                contributors.append([i, p])
        answers.append({"mask": format(upper, "x"), "explaining_compounds": contributors})
    return answers


def learner(directory):
    old_times = {}
    e2 = measure(old_times, "reopen_frozen_theory",
                 lambda: json.loads((directory/"learner.json").read_bytes())["raw"])
    old = measure(old_times, "authenticate_inherited", inherited)
    k, _, primitive = setup()
    width = E1["parameters"]["tuple_width"]
    formulas = [{"literals": r["literals"], "mask": int(r["mask"], 16)} for r in e2["theory"]["formulas"]]
    certified = list(map(int, e2["theory"]["primitive_rules"]))
    shared = list(map(int, e2["theory"]["shared_rules"]))
    stock = measure(old_times, "source_types", lambda: source_types(k, width, old))
    remaps = measure(old_times, "coordinate_transports", lambda: point_permutations(k, width))
    op = measure(old_times, "operation_setup", lambda: operation_table(k, width, primitive))
    rules, funnel = measure(old_times, "compound_synthesis",
                            lambda: synthesize(formulas, stock, certified, k, width, op, remaps))
    cases = measure(old_times, "fresh_experiences", lambda: sample(k, width, old["context"], old["rules"],
                                                                  D1["parameters"], e2["cases"]))
    supporting = measure(old_times, "shared_inference", lambda: apply_theory(cases, formulas, shared, k, width))
    control = measure(old_times, "primitive_inference", lambda: apply_theory(cases, formulas, certified, k, width))
    joint = measure(old_times, "compound_inference",
                    lambda: apply_compounds(k, width, rules, cases, supporting, remaps))
    lower = measure(old_times, "proof_reuse", lambda: replay_recipes(cases, old["proofs"], k, width, primitive))
    status = measure(old_times, "certificates", lambda: certificate_status(joint, lower))
    dump(directory/"compound.json", {"rules": rules, "funnel": funnel, "cases": cases, "shared_upper": supporting,
                                    "primitive_upper": control, "compound_upper": joint,
                                    "lower": lower, "status": status, "timing": old_times})


def controls(directory):
    world, _, primitive = setup()
    cases = json.loads((directory/"compound.json").read_bytes())["cases"]
    dump(directory/"compound_controls.json", direct_bulk(world, primitive, cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("learner", "controls"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    {"learner": learner, "controls": controls}[args.arm](args.directory)
