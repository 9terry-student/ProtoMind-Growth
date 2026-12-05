"""Frozen native developmental trajectories and separate exact controls."""
import argparse
from itertools import product
import json
from pathlib import Path
from random import Random
from time import get_clock_info

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc022.packed import control

from .pilot import PHASE
from .schemas import alter, extract, order, rewrite
from .terms import Exact, freeze, nodes, random_term, replace, sites

E1 = json.loads((PHASE / "registry/E1_DEVELOPMENT.json").read_bytes())
E2 = json.loads((PHASE / "registry/E2_TRANSFER_AND_DIRECT.json").read_bytes())
ARMS = ("live", "rebuild", "fresh", "literal")


def restore(exact, collisions):
    schemas = {}
    for pair, source in collisions.items():
        if exact.evaluate(pair[0]) != exact.evaluate(pair[1]):
            raise ValueError("Fresh execution refuted a native collision")
        rule, _ = extract(pair, exact, E1["rank"])
        schemas.setdefault(rule, source)
    return schemas


def alternative(term, bank, rng, literal, cap):
    options = list(bank)
    locations = list(sites(term))
    for rule in rng.sample(options, min(E1["trial_rules"], len(options))):
        for path, subterm in locations:
            substituted = rewrite(subterm, rule, literal)
            if substituted is not None and substituted != subterm:
                changed = replace(term, path, substituted)
                if nodes(changed) <= cap:
                    return changed, bank[rule], path
    return term, None, None


def learn(seed, arm, *, cold_execution=True):
    rank, cap = E1["rank"], E1["max_nodes"]
    exact = Exact(E1["world"], rank)
    roots = dict(zip(exact.roots, range(rank), strict=True))
    terms, schemas, collisions = roots.copy(), {}, {}
    evidence, checkpoints, timing = [], [], {}
    steps = E1["attempts_per_window"]

    for window in range(E1["windows"]):
        if window and arm == "fresh":
            exact.memo.clear()
            terms, schemas, collisions = roots.copy(), {}, {}
        elif window and arm == "rebuild":
            if cold_execution:
                exact.memo.clear()
            schemas = measure(timing, f"{window}_reconstruct", lambda: restore(exact, collisions))

        def explore():
            for attempt in range(steps):
                event = window * steps + attempt
                rng = Random(seed * 1000003 + event)
                pool = list(terms.values())
                record = {"event": event, "window": window}
                if rng.randrange(100) < E1["proposal_composition_percent"]:
                    left, right = rng.choices(pool, k=2)
                    term = (left, right)
                    if nodes(term) > cap:
                        term = random_term(rng, rank, rng.randint(1, cap))
                    record.update({"kind": "compose", "term": term})
                else:
                    anchor = rng.choice(pool)
                    ticket, delta = rng.randrange(1 << 32), rng.randrange(1, rank)
                    literal = arm == "literal"
                    changed, parent, path = alternative(anchor, collisions if literal else schemas, rng, literal, cap)
                    if parent is not None and exact.evaluate(anchor) != exact.evaluate(changed):
                        raise ValueError("A stored equality changed the native anchor's semantics")
                    term = alter(changed, ticket, delta, rank)
                    record.update({"kind": "edit", "anchor": anchor, "alternate": changed, "parent": parent,
                                   "site": path, "ticket": ticket, "delta": delta, "term": term,
                                   "twin": alter(anchor, ticket, delta, rank)})
                signature = exact.evaluate(term)
                previous = terms.get(signature)
                record.update({"signature": signature, "new": previous is None})
                if previous is None or nodes(term) < nodes(previous):
                    terms[signature] = term
                if previous is not None and term != previous:
                    pair = order((previous, term))
                    if pair not in collisions:
                        collisions[pair] = event
                        schema, lifting = extract(pair, exact, rank)
                        admitted = schema not in schemas
                        schemas.setdefault(schema, event)
                        record.update({"pair": pair, "schema": schema, "admitted": admitted, "lift": lifting})
                record.update({"calls": exact.calls, "hits": exact.hits, "queries": exact.queries})
                evidence.append(record)

        measure(timing, f"{window}_experience", explore)
        checkpoints.append({"window": window, "admissions": list(schemas.values()), "terms": len(terms),
                            "collisions": len(collisions), "products": exact.calls,
                            "execution_cache": len(exact.memo)})
    return {"seed": seed, "arm": arm, "evidence": evidence, "checkpoints": checkpoints, "timing": timing}


def run_native(path):
    path.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        timing, output = {}, []
        for seed in E1["seeds"]:
            output.append(measure(timing, str(seed), lambda: learn(seed, arm)))
        dump(path / f"{arm}.json", {"records": output, "timing": timing})


def simplify(program, schemas):
    trace = []
    while True:
        best, best_gain, source = program, 0, None
        for path, subterm in sites(program):
            for rule, event in schemas:
                if nodes(rule[1]) <= nodes(rule[0]):
                    continue
                new = rewrite(subterm, (rule[1], rule[0]), False)
                if new is None:
                    continue
                gain = nodes(subterm) - nodes(new)
                if gain > best_gain:
                    best, best_gain, source = replace(program, path, new), gain, (event, path)
        if source is None:
            return program, trace
        program = best
        trace.append((source[0], source[1], program))


def cost_levels(exact, maximum):
    smallest = dict.fromkeys(exact.roots, 0)
    groups = [list(exact.roots)]
    for cost in range(1, maximum + 1):
        layer = []
        for a in range(cost):
            b = cost - 1 - a
            for first, second in product(groups[a], groups[b]):
                value = exact.combine(first, second)
                if value not in smallest:
                    smallest[value] = cost
                    layer.append(value)
        groups.append(layer)
    return smallest, list(map(len, groups))


def run_controls(path):
    timing = {}
    exact = Exact(E1["world"], E1["rank"])
    full = measure(timing, "complete_closure", lambda: control(
        exact.roots, exact.op, E2["direct_pair_cap"], E2["direct_state_cap"]))
    prefixes = {}
    for cap in E1["matched_product_checkpoints"]:
        result = measure(timing, f"closure_at_{cap}", lambda: control(
            exact.roots, exact.op, cap, E2["direct_state_cap"]))
        prefixes[str(cap)] = result
    minimal, counts = measure(timing, "minimum_cost_layers",
                              lambda: cost_levels(exact, E2["direct_minimum_cost_cap"]))
    output = {}
    for arm in ARMS:
        output[arm] = []
        d = json.loads((path / f"{arm}.json").read_bytes())
        for record in d["records"]:
            seed = record["seed"]
            rng = Random(seed + E2["held_seed_offset"])
            held = [random_term(rng, E1["rank"], rng.randint(E2["held_nodes_min"], E2["held_nodes_max"]))
                    for _ in range(E2["held_terms_per_seed"])]
            checked = []
            windows = record["checkpoints"]
            for checkpoint in (windows[len(windows) // 2 - 1], windows[-1]):
                schemas = [(freeze(record["evidence"][i]["schema"]), i) for i in checkpoint["admissions"]]
                suffix = f"{arm}_{seed}_{checkpoint['window']}"
                reduced = measure(timing, suffix, lambda: [simplify(t, schemas) for t in held])
                checked.append({"window": checkpoint["window"], "reduced": reduced})
            output[arm].append({"seed": seed, "held": held, "checks": checked})
    clocks = {name: vars(get_clock_info(name)) for name in ("perf_counter", "process_time")}
    dump(path / "controls.json", {"full": full, "prefixes": prefixes, "cost_levels": counts,
                                 "lowest": list(minimal.items()), "transfer": output,
                                 "cost_products": exact.calls, "timing": timing, "clocks": clocks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("learn", "controls"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    {"learn": run_native, "controls": run_controls}[args.phase](args.out)
