"""Independent scalar assessment of native development and held transfer."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns, process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc016.verify import require

HERE = Path(__file__).parent
P = json.loads((HERE / "registry/P0_NEIGHBORHOOD.json").read_bytes())
E1 = json.loads((HERE / "registry/E1_DEVELOPMENT.json").read_bytes())
E2 = json.loads((HERE / "registry/E2_TRANSFER_AND_DIRECT.json").read_bytes())
D1 = json.loads((HERE / "registry/D1_WARM_RECONSTRUCTION.json").read_bytes())
ARMS = ("live", "rebuild", "fresh", "literal")
MEMBERS = {f"{x}.json" for x in (*ARMS, "controls", "warm")}


def tree(value):
    return tuple(tree(x) for x in value) if isinstance(value, list) else value


def jvalue(value):
    return json.loads(json.dumps(value))


def cost(t):
    return 0 if isinstance(t, int) else 1 + sum(map(cost, t))


def traversal(t):
    return [t] if isinstance(t, int) else [-1, *traversal(t[0]), *traversal(t[1])]


def tree_key(t):
    return cost(t), traversal(t)


def paths(t):
    out = [((), t)]
    if isinstance(t, tuple):
        out.extend(((i,) + p, v) for i, child in enumerate(t) for p, v in paths(child))
    return out


def patch(term, path, dest):
    if not path:
        return dest
    out = list(term)
    i, *tail = path
    out[i] = patch(out[i], tail, dest)
    return tuple(out)


def lookup(term, path):
    for i in path:
        term = term[i]
    return term


def edit(term, selector, delta):
    leaves = [(p, v) for p, v in paths(term) if isinstance(v, int)]
    position, value = leaves[selector % len(leaves)]
    return patch(term, position, (value + delta) % E1["rank"])


def sample(rng, n, rank):
    if not n:
        return rng.randrange(rank)
    a = rng.randrange(n)
    return sample(rng, a, rank), sample(rng, n - 1 - a, rank)


def compact(value, k):
    return tuple(sum(1 << i for i, v in enumerate(value) if color == v) for color in range(k))


def expand(value, k, rank):
    return bytes(next(a for a, group in enumerate(value) if (group >> i) & 1) for i in range(k ** rank))


class Scalar:
    def __init__(self, world, rank):
        self.k, operations = make_prims(world)
        self.table = operations[0][2]
        self.roots = tuple(map(bytes, zip(*product(range(self.k), repeat=rank), strict=True)))
        self.full = lru_cache(maxsize=None)(self.full)
        self.clear()

    def clear(self):
        self.memo = set()

    def combine(self, a, b):
        return bytes(self.table[x][y] for x, y in zip(a, b, strict=True))

    def full(self, t):
        if isinstance(t, int):
            return self.roots[t]
        return self.combine(*(self.full(x) for x in t))

    def execute(self, t, meter):
        meter["queries"] += 1
        if isinstance(t, tuple):
            pair = tuple(self.execute(a, meter) for a in t)
            if pair in self.memo:
                meter["hits"] += 1
            else:
                meter["calls"] += 1
                self.memo.add(pair)
        return self.full(t)


def check_pilot(world):
    rank = P["rank"]
    output = []
    for seed in P["seeds"]:
        scalar = Scalar(world, rank)
        meter = Counter()
        rng = Random(seed)
        pool = {}
        for _ in range(P["random_terms"]):
            term = sample(rng, rng.randint(1, P["maximum_nodes"]), rank)
            value = scalar.execute(term, meter)
            known = pool.setdefault(value, [])
            if len(known) < 2 and term not in known:
                known.append(term)

        def adjacent(term):
            return {scalar.execute(patch(term, path, x), meter) for path, old in paths(term)
                    if isinstance(old, int) for x in range(rank) if x != old}

        diff = [len(adjacent(pair[0]) ^ adjacent(pair[1])) for pair in pool.values() if len(pair) == 2]
        output.append({"seed": seed, "observed": len(pool), "paired": len(diff), "informative": sum(n > 0 for n in diff),
                       "symmetric_difference_total": sum(diff), "paid_products": meter["calls"]})
    require(output == json.loads((HERE / "results/opportunity.json").read_bytes()) and
            not set(P["seeds"]) & set(E1["seeds"]) and
            sum(p["informative"] >= P["minimum_informative_pairs"] for p in output) >= 2,
            "Opportunity gate did not reproduce")


def instantiate(pattern, replacement, concrete):
    def unified(a, b, binding):
        if isinstance(a, int):
            if a in binding and binding[a] != b:
                return False
            binding[a] = b
            return True
        return isinstance(b, tuple) and all(unified(x, y, binding) for x, y in zip(a, b, strict=True))

    def subst(expr):
        if isinstance(expr, int):
            return bound[expr]
        return tuple(map(subst, expr))

    bound = {}
    if not unified(pattern, concrete, bound):
        return None
    try:
        return subst(replacement)
    except KeyError:
        return None


def expected_lift(pair, rank):
    counts = [dict(paths(t)) for t in pair]
    compounds = [{t for p, t in row.items() if p and isinstance(t, tuple)} for row in counts]
    shared = compounds[0] & compounds[1]
    occupied = {x for row in counts for x in row.values() if isinstance(x, int)}
    free = sorted(set(range(rank)) - occupied)
    if shared and free:
        largest = sorted(shared, key=lambda x: (-cost(x), traversal(x)))[0]
        rebuilt = []
        for t, locations in zip(pair, counts, strict=True):
            for p, sub in locations.items():
                if sub == largest:
                    t = patch(t, p, free[0])
            rebuilt.append(t)
        return tuple(rebuilt)
    return None


def normalized_equation(pair):
    versions = []
    for a, b in (pair, pair[::-1]):
        code = list(dict.fromkeys(x for t in (a, b) for x in traversal(t) if x >= 0))

        def rename(t):
            if isinstance(t, int):
                return code.index(t)
            return tuple(map(rename, t))

        versions.append((rename(a), rename(b)))
    return min(versions, key=lambda v: (cost(v[0]), traversal(v[0]), traversal(v[1])))


def law_from_event(pair, scalar, meter):
    lift = expected_lift(pair, E1["rank"])
    refutation = None
    if lift is not None:
        first, second = [scalar.execute(a, meter) for a in lift]
        refutation = next((i for i, (x, y) in enumerate(zip(first, second, strict=True)) if x != y), None)
    source = lift if lift is not None and refutation is None else pair
    return normalized_equation(source), {"proposal": jvalue(lift), "counterexample": refutation}


def prefix_stats(snapshots, checkpoints):
    return {str(cap): {"functions": next(count for work, count in reversed(snapshots) if work <= cap),
                       "reached": snapshots[-1][0] >= cap}
            for cap in checkpoints}


def audit_training(world, native, *, warm_rebuild=False):
    scalar = Scalar(world, E1["rank"])
    seed, arm = native["seed"], native["arm"]
    steps = E1["attempts_per_window"]
    require(len(native["checkpoints"]) == E1["windows"] and len(native["evidence"]) == E1["windows"] * steps,
            "Missing registered exposure")
    roots = dict(zip(scalar.roots, range(E1["rank"]), strict=True))
    meter, cumulative, snapshots, totals = Counter(), set(roots), [(0, len(roots))], Counter()
    ancestry, development, held_windows = {}, [], {}
    terms, collisions, schemas = roots.copy(), {}, {}
    for window in range(E1["windows"]):
        windows = Counter()
        if window and (arm == "fresh" or (arm == "rebuild" and not warm_rebuild)):
            scalar.clear()
        if window and arm == "fresh":
            terms, collisions, schemas = roots.copy(), {}, {}
        if window and arm == "rebuild":
            trial = {}
            initial_calls = meter["calls"]
            for pair, source in collisions.items():
                lhs, rhs = map(lambda t: scalar.execute(t, meter), pair)
                require(lhs == rhs, "Rebuild source is not an observed equality")
                rebuilt, _ = law_from_event(pair, scalar, meter)
                trial.setdefault(rebuilt, source)
            windows["rebuild_products"] = meter["calls"] - initial_calls
            require(trial == schemas, "Rebuilding yielded different acquired knowledge")
            schemas = trial
        for i in range(window * steps, (window + 1) * steps):
            e = native["evidence"][i]
            term = tree(e["term"])
            require(e["event"] == i and e["window"] == window and cost(term) <= E1["max_nodes"],
                    "Trace departed from the frozen schedule")
            mode = Random(seed * 1000003 + i).randrange(100) < E1["proposal_composition_percent"]
            require((e["kind"] == "compose") == mode, "Registered proposal schedule changed")
            parent = None
            if e["kind"] == "edit":
                anchor, alternate = tree(e["anchor"]), tree(e["alternate"])
                require(anchor in terms.values() and
                        term == edit(alternate, e["ticket"], e["delta"]) and
                        tree(e["twin"]) == edit(anchor, e["ticket"], e["delta"]), "Edit changed anchor or ticket")
                parent = e["parent"]
                if parent is None:
                    require(alternate == anchor and e["site"] is None, "Unattributed move")
                else:
                    bank = collisions if arm == "literal" else schemas
                    entries = [p for p, event in bank.items() if event == parent]
                    require(len(entries) == 1 and parent < i and cost(alternate) <= E1["max_nodes"], "Inactive parent")
                    first, second = entries[0]
                    sub = lookup(anchor, e["site"])
                    replacement = second if arm == "literal" and sub == first else (
                        instantiate(first, second, sub) if arm != "literal" else None)
                    require(replacement is not None and patch(anchor, e["site"], replacement) == alternate and
                            alternate != anchor and scalar.execute(anchor, meter) == scalar.execute(alternate, meter),
                            "Earlier knowledge did not justify the edit")
            sig = scalar.execute(term, meter)
            require(list(compact(sig, scalar.k)) == e["signature"] and (sig not in terms) == e["new"],
                    "Incorrect exact semantic discovery")
            if parent is not None:
                prior = native["evidence"][parent]["window"] < window
                windows["cross_window_moves"] += prior
                windows["moves"] += 1
                twin = scalar.full(tree(e["twin"]))
                actual_new, twin_new = sig not in terms, twin not in terms
                windows["actual_only"] += actual_new and not twin_new
                windows["twin_only"] += twin_new and not actual_new
                windows["both"] += actual_new and twin_new
                windows["both_different"] += actual_new and twin_new and sig != twin
                windows["neither"] += not actual_new and not twin_new
                windows["cross_window_actual_only"] += prior and actual_new and not twin_new
            original = terms.get(sig)
            if original is None or cost(term) < cost(original):
                terms[sig] = term
            pair = tuple(sorted((original, term), key=tree_key)) if original is not None and original != term else None
            if pair is not None and pair not in collisions:
                require(jvalue(pair) == e["pair"], "Collision provenance changed")
                collisions[pair] = i
                schema, lift = law_from_event(pair, scalar, meter)
                require(jvalue(schema) == e["schema"] and lift == e["lift"] and
                        scalar.full(schema[0]) == scalar.full(schema[1]) and e["admitted"] == (schema not in schemas),
                        "Schema, proof, or exact refutation disagreed")
                windows["lifts_tested"] += lift["proposal"] is not None
                windows["lifts_refuted"] += lift["counterexample"] is not None
                if schema not in schemas:
                    schemas[schema] = i
                    inherited_depth = ancestry.get(parent, 0)
                    cross = parent is not None and native["evidence"][parent]["window"] < window
                    ancestry[i] = inherited_depth + cross
                    windows["admissions"] += 1
                    windows["cross_window_admissions"] += cross
                    windows["two_cross_window_links"] += ancestry[i] >= 2
                    windows["verified_lift_admissions"] += lift["proposal"] is not None and lift["counterexample"] is None
            else:
                require("pair" not in e, "Unexpected or duplicated collision")
            require(all(e[key] == meter[key] for key in ("calls", "hits", "queries")), "Native ledger changed")
            windows["new_to_trajectory"] += sig not in cumulative
            cumulative.add(sig)
            snapshots.append((meter["calls"], len(cumulative)))
        end = native["checkpoints"][window]
        require(end == {"window": window, "admissions": list(schemas.values()), "terms": len(terms),
                        "collisions": len(collisions), "products": meter["calls"], "execution_cache": len(scalar.memo)},
                "Stored checkpoint did not reproduce")
        if window in {E1["windows"] // 2 - 1, E1["windows"] - 1}:
            held_windows[window] = [(rule, event) for rule, event in schemas.items()]
        totals.update(windows)
        development.append({"window": window, **windows, "resident_functions": len(terms),
                            "cumulative_functions": len(cumulative), "resident_schemas": len(schemas),
                            "paid_products": meter["calls"]})
    return {"seed": seed, "arm": arm, "totals": dict(totals), "windows": development,
            "cumulative_functions": len(cumulative), "active_schemas": len(schemas), "meter": dict(meter),
            "stored_bytes": len(json.dumps(list(schemas), separators=(",", ":"))),
            "max_cross_window_chain": max(ancestry.values(), default=0),
            "prefix": prefix_stats(snapshots, E1["matched_product_checkpoints"])}, held_windows, ancestry


def direct_assessment(scalar, data):
    cap = E2["direct_pair_cap"]
    cutoffs = set(E1["matched_product_checkpoints"])
    states, seen = list(scalar.roots), set(scalar.roots)
    prefixes = {}
    work = 0
    for i, v in enumerate(states):
        for j in range(i + 1):
            compare = ((v, states[j]), (states[j], v)) if j != i else ((v, v),)
            for a, b in compare:
                require(work < cap, "Independent complete control exceeded its registered cap")
                item = scalar.combine(a, b)
                if item not in seen:
                    require(len(states) < E2["direct_state_cap"], "Independent state cap exceeded")
                    seen.add(item)
                    states.append(item)
                work += 1
                if work in cutoffs:
                    prefixes[str(work)] = (list(states), work, "work_cutoff")
    require([tuple(a) for a in data["full"][0]] == [compact(v, scalar.k) for v in states] and
            data["full"][1:] == [work, "complete"], "Complete primitive closure changed")
    for key, (part, n, status) in prefixes.items():
        require(data["prefixes"][key] == jvalue(([compact(v, scalar.k) for v in part], n, status)),
                "Direct paid checkpoint changed")

    minimal = {a: 0 for a in scalar.roots}
    strata = {0: set(scalar.roots)}
    for n in range(1, E2["direct_minimum_cost_cap"] + 1):
        after = set()
        for left in range(n):
            after.update(scalar.combine(a, b) for a in strata[left] for b in strata[n - 1 - left])
        strata[n] = after - minimal.keys()
        minimal.update((a, n) for a in strata[n])
    require([len(strata[n]) for n in strata] == data["cost_levels"] and
            {expand(v, scalar.k, E1["rank"]): n for v, n in data["lowest"]} == minimal,
            "Exact minimum-cost strata changed")
    return {"complete_states": len(states), "work": work, "levels": data["cost_levels"],
            "prefix": {k: len(v[0]) for k, v in prefixes.items()}}, minimal


def audit_transfer(scalar, item, window_banks, ancestry, minimum):
    rank = E1["rank"]
    rng = Random(item["seed"] + E2["held_seed_offset"])
    inputs = [sample(rng, rng.randint(E2["held_nodes_min"], E2["held_nodes_max"]), rank)
              for _ in range(E2["held_terms_per_seed"])]
    require(item["held"] == jvalue(inputs), "Held input sample changed")
    output = []
    require(list(window_banks) == [x["window"] for x in item["checks"]], "Missing transfer windows")
    for check in item["checks"]:
        rules = {i: pair for pair, i in window_banks[check["window"]]}
        counts = Counter()
        source_rules = set()
        for original, (final, trace) in zip(inputs, check["reduced"], strict=True):
            old = original
            min_cost = minimum[scalar.full(original)]
            native_sources = []
            for source, at, claimed in trace:
                before, after = rules[source]
                sub = lookup(old, at)
                repl = instantiate(after, before, sub)
                step = tree(claimed)
                require(repl is not None and patch(old, at, repl) == step and
                        cost(step) < cost(old) and scalar.full(step) == scalar.full(old),
                        "Held trace did not apply a verified knowledge artifact")
                old = step
                native_sources.append(source)
            require(old == tree(final) and min_cost <= cost(old) <= cost(original), "Held output failed minimum bound")
            counts["reduced"] += cost(old) < cost(original)
            counts["already_minimal"] += min_cost == cost(original)
            counts["final_minimal"] += min_cost == cost(old)
            counts["input_nodes"] += cost(original)
            counts["output_nodes"] += cost(old)
            counts["minimum_nodes"] += min_cost
            counts["rewrite_steps"] += len(trace)
            counts["uses_two_cross_window_links"] += any(ancestry.get(k, 0) >= 2 for k in native_sources)
            source_rules.update(native_sources)
        counts["distinct_rules_used"] = len(source_rules)
        output.append({"window": check["window"], **counts})
    return output


def behavioral_records(raw):
    return [{k: v for k, v in event.items() if k not in {"calls", "hits", "queries"}} for event in raw["evidence"]]


def warm_assessment(warm, live):
    require([r["seed"] for r in warm["records"]] == E1["seeds"] and
            len(warm["repetitions"]) == D1["repetitions"], "Incomplete warm-cache diagnostic")
    expected = {}
    for r, native in zip(warm["records"], live, strict=True):
        require(r["arm"] == "rebuild" and behavioral_records(r) == behavioral_records(native),
                "Warm rebuild changed a discovery or proposal")
        audit_training(E1["world"], r, warm_rebuild=True)
        ledger = {}
        for name, source in (("live", native), ("rebuild", r)):
            raw = json.dumps(behavioral_records(source), separators=(",", ":"), sort_keys=True)
            ledger[name] = {"digest": sha256(raw.encode("ascii")).hexdigest(),
                            **{k: source["evidence"][-1][k] for k in ("calls", "hits", "queries")}}
        expected[r["seed"]] = ledger
    for repetition in warm["repetitions"]:
        require([r["seed"] for r in repetition] == E1["seeds"], "Warm diagnostic re-ordered a seed")
        for sample in repetition:
            require(sample["meters"] == expected[sample["seed"]] and set(sample["timing"]) == {"live", "rebuild"},
                    "Warm replay changed the work ledger")
    return warm["repetitions"]


def assess(data):
    cpu, wall = process_time_ns(), perf_counter_ns()
    scalar = Scalar(E1["world"], E1["rank"])
    check_pilot(E1["world"])
    direct, minimum = direct_assessment(scalar, data["controls"])
    result = {"direct": direct, "arms": {}, "rebuild_identical": True,
              "control_timing": data["controls"]["timing"], "clocks": data["controls"]["clocks"]}
    for arm in ARMS:
        a = data[arm]
        t = data["controls"]["transfer"][arm]
        require([r["seed"] for r in a["records"]] == E1["seeds"] == [r["seed"] for r in t],
                "An enrolled seed is missing or moved")
        records = []
        for i, (native, held) in enumerate(zip(a["records"], t, strict=True)):
            require(native["arm"] == arm, "Incorrect arm tag")
            overview, banks, ancestry = audit_training(E1["world"], native)
            overview["transfer"] = audit_transfer(scalar, held, banks, ancestry, minimum)
            overview["timing"] = native["timing"]
            overview["whole_timing"] = a["timing"][str(native["seed"])]
            records.append(overview)
            if arm == "rebuild":
                result["rebuild_identical"] &= behavioral_records(native) == behavioral_records(data["live"]["records"][i])
        result["arms"][arm] = records
    result["warm_cache"] = warm_assessment(data["warm"], data["live"]["records"])
    result["verification"] = {"cpu_ns": process_time_ns() - cpu, "wall_ns": perf_counter_ns() - wall}
    return result


def archive(path):
    with ZipFile(path) as bundle:
        require(set(bundle.namelist()) == MEMBERS and len(bundle.namelist()) == len(MEMBERS),
                "Archive membership mismatch")
        return {name[:-5]: json.loads(bundle.read(name)) for name in sorted(MEMBERS)}


def without_clock(item):
    if isinstance(item, dict):
        return {k: without_clock(v) for k, v in item.items() if k not in {"timing", "clocks"}}
    if isinstance(item, list):
        return [without_clock(v) for v in item]
    return item


def verify_hashes(folder):
    targets = {"opportunity.json", "summary.json", "run.zip"}
    found = set()
    for line in (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        value, name = line.split()
        require(name in targets and name not in found, "Invalid checksum manifest")
        require(sha256((folder / name).read_bytes()).hexdigest() == value, f"Changed artifact: {name}")
        found.add(name)
    require(found == targets, "Incomplete checksum manifest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE / "results/run.zip")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    frozen = args.archive.parent.resolve() == (HERE / "results").resolve()
    if frozen:
        verify_hashes(args.archive.parent)
    evidence = archive(args.archive)
    readout = assess(evidence)
    if args.replay:
        require(without_clock(evidence) == without_clock(archive(args.replay)), "Fresh raw evidence changed")
    if args.out:
        dump(args.out, readout)
    if frozen:
        expected = json.loads((args.archive.parent / "summary.json").read_bytes())
        require({k: v for k, v in readout.items() if k != "verification"} ==
                {k: v for k, v in expected.items() if k != "verification"}, "Frozen summary changed")
    print("Exact closure:", readout["direct"])
    for arm, r in readout["arms"].items():
        print(arm, [[x["cumulative_functions"], x["meter"]["calls"], x["max_cross_window_chain"]] for x in r])
