"""Independent scalar and theorem checks for FKC-028."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns, process_time_ns
from zipfile import ZipFile

from fkc004.lineage import dump
from fkc016.verify import require
from fkc027.verify import Scalar, compact, lookup, paths

from .shared import D1, held
from .source import HERE, SPEC, sources

MEMBERS = {"native.json", "direct.json", "shared.json"}


def serialized(value):
    return json.loads(json.dumps(value))


def role_values(model, role):
    hole = role["hole"]
    lhs, rhs = map(model.full, map(tree, role["proposal"]))
    width = len(lhs)
    stride = model.k ** (SPEC["rank"] - hole - 1)
    guards = []
    for i in range(width):
        start = i - ((i // stride) % model.k) * stride
        guards.append(frozenset(v for v in range(model.k) if lhs[start + v * stride] == rhs[start + v * stride]))
    return guards


def tree(value):
    return tuple(tree(x) for x in value) if isinstance(value, list) else value


def masks(guards, k):
    return [sum(1 << i for i, choices in enumerate(guards) if v in choices) for v in range(k)]


def belongs(guards, value):
    return all(v in row for v, row in zip(value, guards, strict=True))


def local_witnesses(table, guards):
    out = []
    for a, b in product(range(len(table)), repeat=2):
        v = table[a][b]
        for i, options in enumerate(guards):
            if a in options and b in options and v not in options:
                out.append([i, a, b, v])
                break
    return out


def observed_nonclosure(model, guards, eligible):
    """Test exact closure without comparing every pair of candidate programs."""
    if not eligible:
        return None
    for i, options in enumerate(guards):
        seen = {f[i]: f for f in eligible}
        for a, b in product(seen, repeat=2):
            v = model.table[a][b]
            if v not in options:
                first, second = seen[a], seen[b]
                result = model.combine(first, second)
                require(not belongs(guards, result), "Invalid executable counterexample")
                return {"index": i, "local": [a, b, v], "first": compact(first, model.k),
                        "second": compact(second, model.k), "product": compact(result, model.k)}
    return None


def primitive_family(model):
    states = list(model.roots)
    idx = set(states)
    effort = 0
    for j, right in enumerate(states):
        for i, left in enumerate(states[:j + 1]):
            for a, b in ((left, right), (right, left)) if i < j else ((left, right),):
                z = model.combine(a, b)
                effort += 1
                if z not in idx:
                    idx.add(z)
                    states.append(z)
    return sorted(states, key=lambda x: compact(x, model.k)), effort


def check_native_role(model, case, guards):
    left, right = map(tree, case["concrete"])
    x, y = map(tree, case["proposal"])
    hole = case["hole"]
    require(model.full(left) == model.full(right), "An original collision was not exact")
    require(model.full(x)[case["refutation"]] != model.full(y)[case["refutation"]],
            "Archived open refutation changed")
    positions = [p for p, value in paths(x) if value == hole]
    require(bool(positions) and any(value == hole for _, value in paths(y)), "Open slot is absent")
    filler = lookup(left, positions[0])

    def fill(t):
        if isinstance(t, int):
            return filler if t == hole else t
        return tuple(fill(v) for v in t)

    require(fill(x) == left and fill(y) == right and belongs(guards, model.full(filler)),
            "The native concrete filler failed the reconstructed condition")


def verify_trial(model, guards, literal, trial, seed, shortcut):
    seen = list(f for f in literal if belongs(guards, f))
    starters = len(seen)
    known = set(seen)
    stream = Random(seed)
    frontier = list(range(starters))
    calls, hits = set(), 0
    tally = Counter()
    for block in trial["trace"]:
        require(bool(frontier) and len(block) == SPEC["pair_attempts"], "Unexpected continuation breadth")
        size = len(seen)
        for a, b, raw, disposition in block:
            chosen, choose_other = stream.choice(frontier), stream.randrange(size)
            expected = (choose_other, chosen) if stream.getrandbits(1) else (chosen, choose_other)
            require((a, b) == expected, "Family continuation changed the proposal schedule")
            parents = seen[a], seen[b]
            value = model.combine(*parents)
            hits += parents in calls
            calls.add(parents)
            if value in known:
                state = "repeated"
                tally["seen_again"] += 1
            else:
                valid = belongs(guards, value)
                known.add(value)
                tally["entailed_new" if shortcut else "checks"] += 1
                if shortcut:
                    require(valid, "Claimed induction did not preserve membership")
                state = "admitted" if valid else "excluded"
                if valid:
                    seen.append(value)
                    tally["produced"] += 1
                else:
                    tally["invalid"] += 1
            require(disposition == state and raw == list(compact(value, model.k)), "Primitive continuation changed")
        frontier = list(range(size, len(seen)))
    require(len(trial["trace"]) == SPEC["generation_count"] or not frontier, "Missing productive generation")
    require(trial["seeds"] == [list(compact(f, model.k)) for f in seen[:starters]] and
            trial["new"] == [list(compact(f, model.k)) for f in seen[starters:]], "Native family changed")
    ledger = {"initial_checks": len(literal), "seed_count": starters, "products": len(calls) + hits}
    ledger.update({k: tally[k] for k in ("checks", "entailed_new", "seen_again", "invalid", "produced")})
    require(trial["stats"] == ledger, "Candidate accounting changed")
    return {"primitive_calls": len(calls), "primitive_hits": hits}


def audit_e1(model, acquired, direct, full):
    cohorts = []
    frozen_src = list(sources())
    for evidence, assessment, src in zip(acquired["cohorts"], direct["cohorts"], frozen_src, strict=True):
        seed = src["seed"]
        require(evidence["seed"] == assessment["seed"] == seed and
                evidence["source_roles"] == src["roles_available"] and
                evidence["observed_subterms"] == len(src["terms"]), "Registered source window changed")
        meter, cold_meter = Counter(), Counter()
        model.clear()
        cold = Scalar(SPEC["world"], SPEC["rank"])
        literal = sorted({model.execute(t, meter) for t in src["terms"]}, key=lambda r: compact(r, model.k))
        require(evidence["literal"] == [list(compact(v, model.k)) for v in literal], "Literal bank changed")
        literal_set = set(literal)
        literal_bm = sum(1 << i for i, x in enumerate(full) if x in literal_set)
        require(int(assessment["literal_bitmap"], 16) == literal_bm, "Literal census changed")
        indexed = {}
        roles = []
        for item, case in zip(evidence["contexts"], src["cases"], strict=True):
            require(item["source"] == serialized(case), "Held or wrong role was enrolled")
            for expression in case["proposal"]:
                require(model.execute(expression, meter) == cold.execute(expression, cold_meter),
                        "Primitive recompilation differed")
            guards = role_values(model, case)
            check_native_role(model, case, guards)
            require(item["condition"] == masks(guards, model.k), "Independent guard reconstruction disagrees")
            refutes = local_witnesses(model.table, guards)
            require(item["local_obstructions"] == refutes, "Native closure result changed")
            mask = sum(1 << i for i, value in enumerate(full) if belongs(guards, value))
            event = case["event"]
            require(format(mask, "x") == assessment["families"][str(event)], "Direct family census changed")
            indexed[event] = (guards, mask, not refutes)
            for arm, trial in item["arms"].items():
                got = verify_trial(model, guards, literal, trial, seed * 1000003 + event,
                                   arm == "certified" and not refutes)
                require(got == item["work"][arm], "Primitive product meter changed")
            direct_trial = item["arms"]["literal_direct"]
            proof_trial = item["arms"]["certified"]
            require(all(direct_trial[k] == proof_trial[k] for k in ("seeds", "new", "trace")), "Paired arms disagree")
            roles.append({"event": event, "inductive": not refutes, "family_size": mask.bit_count(),
                          "outside_literal": (mask & ~literal_bm).bit_count(),
                          "new": len(proof_trial["new"]), "omitted_checks": proof_trial["stats"]["entailed_new"],
                          "primitive_products": proof_trial["stats"]["products"],
                          "primitive_unique_products": item["work"]["certified"]["primitive_calls"],
                          "initial_checks": proof_trial["stats"]["initial_checks"],
                          "positive_generations": sum(any(e[3] == "admitted" for e in run) for run in proof_trial["trace"]),
                          "timing": item["timing"]})
        require(meter["calls"] == evidence["native_calls"] and meter["hits"] == evidence["native_hits"] and
                cold_meter["calls"] == evidence["cold_context_calls"] and cold_meter["hits"] == evidence["cold_context_hits"],
                "Acquisition or cold cost meter changed")
        paired = [(a, b) for a, b in combinations(indexed, 2) if indexed[a][2] and indexed[b][2] and
                  indexed[a][1] != indexed[b][1]]
        known = {x[1] for x in indexed.values()}
        joint, strict, strict_unseen = set(), set(), set()
        joints = {tuple(row["parents"]): row for row in assessment["intersections"]}
        require(set(joints) == set(paired) and len(joints) == len(assessment["intersections"]),
                "Joint parent census changed")
        for a, b in paired:
            result = joints[a, b]
            two = [x & y for x, y in zip(indexed[a][0], indexed[b][0], strict=True)]
            qualify = sum(1 << j for j, value in enumerate(full) if belongs(two, value))
            unseen = qualify & ~literal_bm
            require(result == {"parents": [a, b], "condition": masks(two, model.k),
                               "bitmap": format(qualify, "x"), "unseen": unseen.bit_count()},
                    "Joint construction disagrees with independent direct checking")
            require(not local_witnesses(model.table, two), "Joint certificate lost induction")
            if qualify:
                joint.add(qualify)
            if qualify and qualify not in known:
                strict.add(qualify)
                if unseen:
                    strict_unseen.add(qualify)
        cohorts.append({"seed": seed, "literal_size": len(literal), "subterms": len(src["terms"]),
                        "role_pool": src["roles_available"], "roles": roles,
                        "cross_role_pairs": len(paired), "distinct_nonempty_joint": len(joint),
                        "strict_new_joint": len(strict), "strict_new_joint_unseen": len(strict_unseen),
                        "all_distinct_new": len({tuple(v) for item in evidence["contexts"]
                                                 for v in item["arms"]["certified"]["new"]}),
                        "native_work": dict(meter), "cold_context_work": dict(cold_meter),
                        "literal_acquisition_timing": evidence["timing"]["materialize_literal"],
                        "census_timing": assessment["timing"]})
    return cohorts


def audit_shared(model, data, complete):
    law = data["learner"]
    require(law["observations"] == model.table, "Primitive carrier observation changed")
    candidates = []
    for z in range(model.k):
        first = next(([a, b, model.table[a][b]] for x in range(model.k)
                      for a, b in ((z, x), (x, z)) if model.table[a][b] != z), None)
        second = next(([a, b, model.table[a][b]] for a, b in product(range(model.k), repeat=2)
                       if model.table[a][b] not in {a, b, z}), None)
        subsets = [{i for i in range(model.k) if bit >> i & 1} for bit in range(1 << model.k) if bit >> z & 1]
        closed = all(not {model.table[a][b] for a, b in product(s, repeat=2)} - s for s in subsets)
        require(closed == (second is None), "Finite subset proof did not reproduce")
        require(law["tested"][z] == {"element": z, "nonabsorbing": first, "escaping": second,
                                     "absorption_tests": 2 * model.k, "cover_tests": model.k ** 2},
                "Primitive search ledger changed")
        if first is None and closed:
            candidates.append(z)
    require(law["admitted"] == candidates and len(data["timing"]) == D1["repetitions"],
            "Registered carrier rule or timing changed")
    result, gaps = {}, []
    meter = Counter()
    model.clear()
    for e, role in zip(data["observations"], held(), strict=True):
        require(e["role"] == serialized(role), "Held selection changed")
        guard = role_values(model, role)
        for t in role["proposal"]:
            model.execute(t, meter)
        blocks = local_witnesses(model.table, guard)
        predicted = bool(candidates) and all(any(t == role["hole"] for _, t in paths(x)) for x in role["proposal"])
        require(e["condition"] == masks(guard, model.k) and e["proof"] == predicted and e["blockers"] == blocks,
                "Held direct and certificate output changed")
        census = [x for x in complete if belongs(guard, x)]
        refutation = observed_nonclosure(model, guard, census) if blocks else None
        if predicted:
            require(not blocks and all(z in row for z in candidates for row in guard),
                    "Held scope contradicted the structural theorem")
        stats = result.setdefault(role["variant"], Counter())
        stats["roles"] += 1
        stats["certified"] += predicted
        stats["local_obstructions"] += bool(blocks)
        stats["executable_obstructions"] += refutation is not None
        stats["empty_families"] += not census
        if refutation:
            gaps.append({"role": role, **refutation})
    require(data["work"] == {"paid_products": meter["calls"], "cache_hits": meter["hits"]},
            "Held primitive reconstruction meter changed")
    return {"law": candidates, "variants": result, "actual_obstructions": gaps, "timing": data["timing"],
            "work": data["work"]}


def load_bundle(path):
    with ZipFile(path) as z:
        require(set(z.namelist()) == MEMBERS and len(z.namelist()) == len(MEMBERS), "Wrong frozen archive members")
        return {name[:-5]: json.loads(z.read(name)) for name in sorted(MEMBERS)}


def assess(data):
    cpu, wall = process_time_ns(), perf_counter_ns()
    model = Scalar(SPEC["world"], SPEC["rank"])
    full, effort = primitive_family(model)
    require(data["direct"]["catalogue"] == [list(compact(f, model.k)) for f in full] and
            data["direct"]["applications"] == effort, "Unrestricted exact primitive catalogue changed")
    require({(c["seed"], r["source"]["event"]) for c in data["native"]["cohorts"] for r in c["contexts"]}.isdisjoint(
        {(e["role"]["seed"], e["role"]["event"]) for e in data["shared"]["observations"]}),
        "E1 and D1 roles overlap")
    return {"direct": {"functions": len(full), "products": effort, "timing": data["direct"]["timing"]},
            "cohorts": audit_e1(model, data["native"], data["direct"], full),
            "shared": audit_shared(model, data["shared"], full), "native_timing": data["native"]["timing"],
            "clocks": data["native"]["clocks"],
            "verification": {"cpu_ns": process_time_ns() - cpu, "wall_ns": perf_counter_ns() - wall}}


def deterministic(x):
    if isinstance(x, dict):
        return {k: deterministic(v) for k, v in x.items() if k not in {"timing", "clocks"}}
    if isinstance(x, list):
        return [deterministic(v) for v in x]
    return x


def verify_hashes(folder):
    names = set()
    for line in (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, name = line.split()
        require(name in {"run.zip", "summary.json"} and name not in names and
                sha256((folder / name).read_bytes()).hexdigest() == expected, "An archived checksum changed")
        names.add(name)
    require(names == {"run.zip", "summary.json"}, "Incomplete SHA256SUMS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE / "results/run.zip")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    frozen = args.archive.parent.resolve() == (HERE / "results").resolve()
    if frozen:
        verify_hashes(args.archive.parent)
    evidence = load_bundle(args.archive)
    report = assess(evidence)
    if args.replay:
        require(deterministic(evidence) == deterministic(load_bundle(args.replay)), "Fresh raw replay changed")
    if args.out:
        dump(args.out, report)
    if frozen:
        saved = json.loads((HERE / "results/summary.json").read_bytes())
        require({k: v for k, v in serialized(report).items() if k != "verification"} ==
                {k: v for k, v in saved.items() if k != "verification"}, "Frozen independent readout changed")
    print("Primitive scope:", report["direct"]["functions"])
    print("Held closure:", report["shared"]["variants"])
    for c in report["cohorts"]:
        print(c["seed"], len(c["roles"]), sum(r["new"] for r in c["roles"]), c["strict_new_joint_unseen"])
