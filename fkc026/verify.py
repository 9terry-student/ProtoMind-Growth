"""Independent primitive semantics, shortest distinctions, and exact count verification."""
import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import combinations, product
import json
from math import isqrt
from pathlib import Path
from random import Random
from time import perf_counter_ns, process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc016.verify import require
from fkc022.verify import WORLD
from fkc023.source import source
from fkc023.verify import verify_law
from fkc024.source import generative

HERE = Path(__file__).parent
E1 = json.loads((HERE / "registry/E1_CONTEXTUAL_BEHAVIOR.json").read_bytes())
E2 = json.loads((HERE / "registry/E2_TRACE_LAWS.json").read_bytes())
P0 = json.loads((HERE / "registry/P0_OPPORTUNITY.json").read_bytes())
ARMS = ("retained", "reconstructed", "primitive")
MEMBERS = {f"{x}.json" for x in (*ARMS, "controls")}


def checked_fields(size, rank, width, seed):
    points = tuple(product(range(size), repeat=rank))
    return tuple(points[i] for i in sorted(Random(seed).sample(range(len(points)), width)))


def carrier(table, points):
    size = len(table)
    identity = tuple(range(size)) * len(points)
    graph, ids, profiles, prefix = [], {identity: 0}, [], [()]
    states = [identity]
    for i, function in enumerate(states):
        profile = []
        for j in range(len(points)):
            row = function[j * size:(j + 1) * size]
            profile.append(tuple(next(h for h in range(size) if row[h] == x) for x in row))
        profiles.append(tuple(profile))
        row = []
        for x in range(len(points[0])):
            constants = tuple(p[x] for p in points for _ in range(size))
            for operands in ((function, constants), (constants, function)):
                next_map = tuple(table[a][b] for a, b in zip(*operands, strict=True))
                if next_map not in ids:
                    ids[next_map] = len(states)
                    states.append(next_map)
                    prefix.append(prefix[i] + (len(row),))
                row.append(ids[next_map])
        graph.append(row)
    return states, graph, profiles, prefix


def shortest_distances(edges, profiles):
    reverse = defaultdict(list)
    distances = {}
    pending = deque()
    for i, j in combinations(range(len(edges)), 2):
        here = (i, j)
        if profiles[i] != profiles[j]:
            distances[here] = 0
            pending.append(here)
        for a, b in zip(edges[i], edges[j], strict=True):
            if a != b:
                pair = (min(a, b), max(a, b))
                reverse[pair].append(here)
    while pending:
        dest = pending.popleft()
        for here in reverse[dest]:
            if here not in distances:
                distances[here] = distances[dest] + 1
                pending.append(here)
    return distances


def execute(edges, start, word):
    for letter in word:
        start = edges[start][letter]
    return start


def normalized(value):
    return json.loads(json.dumps(value))


def check_behavior(raw, distances, record, proof, cap):
    states, edges, profiles, prefixes = raw
    machine, knowledge = record["machine"], record["quotient"]
    decoded = [tuple(x for m in s for x in m) for s in machine["decoded"]]
    index = {v: i for i, v in enumerate(states)}
    ids = [index[row] for row in decoded]
    assert_complete = (machine["status"] == "complete" and len(ids) <= cap and
                       set(ids) == set(range(len(states))) and ids[0] == 0)
    require(assert_complete, "Native behavioral orbit missed a directly reachable map")
    require(len({tuple(v) if proof else tuple(map(tuple, v)) for v in machine["states"]}) == len(ids),
            "Native worklist repeated an encoded state")
    if proof:
        size = len(machine["decoded"][0][0])
        for (head, bits), row in zip(machine["states"], decoded, strict=True):
            anchors = (tuple(range(size)) * len(record["field"]) if head == 0 else
                       tuple(p[head - 1] for p in record["field"] for _ in range(size)))
            unpacked = tuple(proof["bounds"][a][int(bool((bits >> i) & 1))]
                             for i, a in enumerate(anchors))
            require(row == unpacked, "Learned representation decoded to a different map")
    else:
        require(machine["states"] == machine["decoded"] and ids == list(range(len(states))) and
                machine["prefixes"] == normalized(prefixes), "Primitive arm did not enumerate the raw maps")
    for i, scalar in enumerate(ids):
        require(machine["profiles"][i] == normalized(profiles[scalar]), "Observed kernel changed")
        require([ids[j] for j in machine["edges"][i]] == edges[scalar], "Incorrect native transition")
        require(execute(machine["edges"], 0, machine["prefixes"][i]) == i,
                "Native evidence does not execute to the claimed state")
    layers = knowledge["layers"]
    require(len(layers) == max(distances.values(), default=0) + 1,
            "Refinement stopped before the exact behavioral distance")
    for i, j in combinations(range(len(ids)), 2):
        steps = distances.get(tuple(sorted((ids[i], ids[j]))), len(layers))
        require(all((l[i] != l[j]) == (steps <= d) for d, l in enumerate(layers)),
                "A reported class disagrees with exact distinguishing depth")
    expected_split_events = set()
    for d in range(1, len(layers)):
        old, new = layers[d - 1:d + 1]
        classes = defaultdict(set)
        for a, b in zip(old, new, strict=True):
            classes[a].add(b)
        expected_split_events.update((d, a) for a, b in classes.items() if len(b) > 1)
    seen = set()
    for hit in knowledge["splits"]:
        first, second, depth, suffix = (hit[k] for k in ("first", "second", "depth", "suffix"))
        old = layers[depth - 1]
        target = (depth, old[first])
        require(old[first] == old[second] and target not in seen and len(suffix) == depth and
                distances[tuple(sorted((ids[first], ids[second])))] == depth, "Nonminimal split witness")
        p = execute(edges, ids[first], suffix)
        q = execute(edges, ids[second], suffix)
        require(profiles[p] != profiles[q], "Distinguishing suffix did not distinguish")
        seen.add(target)
    require(seen == expected_split_events, "Split evidence was incomplete or duplicated")
    final = layers[-1]
    require(final[0] == 0 and set(final) == set(range(len(knowledge["edges"]))), "Invalid class IDs")
    for i, label in enumerate(final):
        require(knowledge["edges"][label] == [final[j] for j in machine["edges"][i]] and
                knowledge["profiles"][label] == machine["profiles"][i], "Quotient lost trace semantics")
    return {"states": len(ids), "immediate_profiles": len(set(profiles)), "classes": len(set(final)),
            "refinement_rounds": len(layers) - 1, "split_witnesses": len(seen),
            "transition_count": sum(map(len, machine["edges"]))}


def scalar_step(values, edges):
    next_values = [0] * len(values)
    for i, v in enumerate(values):
        if v:
            for j in edges[i]:
                next_values[j] += v
    return next_values


def modular_rank(rows, modulus):
    matrix = {}
    for row in rows:
        v = [x % modulus for x in row]
        for i, a in matrix.items():
            factor = v[i]
            if factor:
                v = [(x - factor * y) % modulus for x, y in zip(v, a, strict=True)]
        pivot = next((i for i, x in enumerate(v) if x), None)
        if pivot is not None:
            inv = pow(v[pivot], -1, modulus)
            matrix[pivot] = [(x * inv) % modulus for x in v]
    return len(matrix)


def check_law(edges, law):
    require(law["status"] == "certified", "Missing complete native law")
    coeff = law["coefficients"]
    degree = len(coeff)
    require(0 < degree <= E2["distribution_cap"], "Recurrence degree exceeds the registered bound")
    v = [1] + [0] * (len(edges) - 1)
    for expected in law["initial"]:
        require(expected == v, "Recurrence uses an invalid prefix")
        v = scalar_step(v, edges)
    require(len(law["initial"]) == degree and law["dependency"] == v and
            v == [sum(row[i] * q for row, q in zip(law["initial"], coeff, strict=True))
                  for i in range(len(v))], "The claimed exact recurrence fails its inductive base")
    prime = next((p for p in E2["rank_check_primes"] if modular_rank(law["initial"], p) == degree), None)
    return {"degree": degree, "nonzero_coefficients": sum(bool(q) for q in coeff),
            "rank_witness_prime": prime, "elimination_entries": law["elimination_entries"]}


def independent_counts(edges, profiles, lengths):
    result, short = {}, {}
    literal_limit = E2["literal_word_check_through"]
    values = [1] + [0] * (len(edges) - 1)
    for n in range(max(lengths) + 1):
        if n in lengths or n <= literal_limit:
            groups = defaultdict(int)
            for i, profile in enumerate(profiles):
                groups[profile] += values[i]
            require(sum(groups.values()) == len(edges[0]) ** n, "Lost trace multiplicity")
            if n <= literal_limit:
                short[n] = +Counter(groups)
            if n in lengths:
                result[str(n)] = [[p, format(c, "x")] for p, c in sorted(groups.items())]
        if n != max(lengths):
            values = scalar_step(values, edges)
    literal = [0]
    for n in range(literal_limit + 1):
        observed = Counter(profiles[i] for i in literal)
        require(short[n] == observed, "Explicit word enumeration refuted counts")
        if n != literal_limit:
            literal = [j for i in literal for j in edges[i]]
    return normalized(result)


def check_pilot(size, table):
    got = []
    for seed in P0["seeds"]:
        states, edges, profiles, _ = carrier(table, checked_fields(size, P0["rank"], P0["width"], seed))
        options = defaultdict(set)
        for p, row in zip(profiles, edges, strict=True):
            options[p].add(tuple(profiles[j] for j in row))
        got.append({"seed": seed, "complete": True, "states_seen": len(states),
                    "transitions": sum(map(len, edges)), "profiles": len(options),
                    "one_step_conflicting_profiles": sum(len(x) > 1 for x in options.values())})
    require(got == json.loads((HERE / "results/opportunity.json").read_bytes()) and
            all(d["states_seen"] <= P0["state_cap"] for d in got) and
            sum(d["one_step_conflicting_profiles"] > 0 for d in got) >= 2 and
            not set(P0["seeds"]) & set(E1["seeds"]), "Opportunity check changed")


def read_archive(path):
    with ZipFile(path) as archived:
        require(set(archived.namelist()) == MEMBERS and len(archived.namelist()) == len(MEMBERS),
                "Unexpected frozen artifacts")
        return {name[:-5]: json.loads(archived.read(name)) for name in sorted(MEMBERS)}


def assess(data):
    cpu, wall = process_time_ns(), perf_counter_ns()
    size, ops = make_prims(WORLD)
    table = ops[0][2]
    require(all(p > 1 and all(p % i for i in range(2, isqrt(p) + 1)) for p in E2["rank_check_primes"]),
            "A rank witness modulus is composite")
    proof = verify_law(size, [v for row in table for v in row], source(), generative())
    require(data["retained"]["prerequisite"] == data["reconstructed"]["prerequisite"] == proof and
            data["primitive"]["prerequisite"] is None, "Prerequisite control did not reproduce independently")
    check_pilot(size, table)
    require(all(len(z["records"]) == len(E1["seeds"]) for z in data.values()),
            "An arm diverged from the registered field count")
    fields = []
    for i, seed in enumerate(E1["seeds"]):
        points = checked_fields(size, E1["rank"], E1["width"], seed)
        raw = carrier(table, points)
        distances = shortest_distances(raw[1], raw[2])
        aggregate = {"seed": seed, "arms": {}}
        for arm in ARMS:
            record = data[arm]["records"][i]
            require(record["seed"] == seed and record["field"] == normalized(points), "Seeded scope changed")
            spec = check_behavior(raw, distances, record, data[arm]["prerequisite"], E1["state_cap_per_field_arm"])
            numerical = check_law(record["quotient"]["edges"], record["law"])
            spec["model_bytes"] = len(json.dumps(
                {"quotient": {k: record["quotient"][k] for k in ("edges", "profiles")}, "law": {
                 k: record["law"][k] for k in ("coefficients", "initial")}}, separators=(",", ":")))
            spec["timing"] = record["timing"]
            spec["law"] = numerical
            aggregate["arms"][arm] = spec
            if arm == "primitive":
                aggregate["unrefined"] = check_law(record["machine"]["edges"], record["unrefined_law"])
                aggregate["raw_graph_bytes"] = len(json.dumps(
                    {k: record["machine"][k] for k in ("edges", "profiles")}, separators=(",", ":")))
        reference = independent_counts(raw[1], raw[2], E2["assessment_lengths"])
        encoded = sha256(json.dumps(reference, separators=(",", ":"), sort_keys=True).encode("ascii")).hexdigest()
        baseline = data["controls"]["records"][i]
        require(baseline["seed"] == seed and baseline["status"] == "complete" and
                baseline["counts"] == reference and set(baseline["digests"]) == {
            "raw_propagate", "raw_matrix", "quotient_propagate", "quotient_matrix", *ARMS, "unrefined"
        } and set(baseline["digests"].values()) == {encoded}, "An exact count route disagreed")
        aggregate["control_timing"] = baseline["timing"]
        aggregate["checked_profile_lengths"] = len(reference) * len(set(raw[2]))
        fields.append(aggregate)
    return {"scope": WORLD, "fields": fields, "acquisition": {a: data[a]["timing"] for a in ARMS},
            "clocks": data["controls"]["clocks"], "verification": {"cpu_ns": process_time_ns() - cpu,
                                                                    "wall_ns": perf_counter_ns() - wall}}


def remove_clocks(x):
    if isinstance(x, dict):
        return {k: remove_clocks(v) for k, v in x.items() if k not in {"timing", "clocks"}}
    if isinstance(x, list):
        return [remove_clocks(v) for v in x]
    return x


def verify_hashes(folder):
    found = set()
    for line in (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, name = line.split()
        require(name in {"opportunity.json", "run.zip", "summary.json"} and name not in found,
                "Unexpected checksum entry")
        require(sha256((folder / name).read_bytes()).hexdigest() == expected, f"Changed file {name}")
        found.add(name)
    require(len(found) == 3, "Incomplete checksum manifest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE / "results/run.zip")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    frozen = args.archive.parent.resolve() == (HERE / "results").resolve()
    if frozen:
        verify_hashes(args.archive.parent)
    data = read_archive(args.archive)
    result = assess(data)
    if args.replay:
        replay = read_archive(args.replay)
        assess(replay)
        require(remove_clocks(data) == remove_clocks(replay), "Non-timing raw evidence changed on replay")
    if args.out:
        dump(args.out, result)
    if frozen:
        expected = json.loads((args.archive.parent / "summary.json").read_bytes())
        require({k: v for k, v in result.items() if k != "verification"} ==
                {k: v for k, v in expected.items() if k != "verification"}, "Frozen summary changed")
    for r in result["fields"]:
        print(r["seed"], {a: [s["states"], s["classes"], s["law"]["degree"]] for a, s in r["arms"].items()})
