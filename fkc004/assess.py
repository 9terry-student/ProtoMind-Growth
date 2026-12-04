"""Independent readout for completed FKC-004 lineages."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import json
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc001.evaluator.gt import IndependentSemantics
from fkc002.evaluator.assess import bank_world, soundness
from fkc003.anchors import SQUAG, hall_counterexamples, hall_table
from fkc003.live import novel_model_witnesses
from fkc003.replay import build, sample

from .lineage import REGISTRY, dump


def variables(term):
    if isinstance(term, int):
        return {term}
    return set().union(*(variables(x) for x in term[1:]))


def primitive(term):
    return isinstance(term, int) or (term[0] == 0 and len(term) == 3
                                     and all(primitive(x) for x in term[1:]))


def active_primitive(laws):
    return [(i, a) for i, a in enumerate(laws) if a["kind"] == "axiom"
            and a["origin"] != "def" and primitive(a["lhs"]) and primitive(a["rhs"])]


def replay(world, snap, workloads):
    k, prims = make_prims(world)
    audit = soundness(snap, k, prims)
    if audit["false"] or audit["concept_tables_false"]:
        raise ValueError(f"Independent execution rejected a {world} snapshot")
    kb = build(world, snap, range(len(snap["bridges"])))
    out = {}
    for scope, queries in workloads.items():
        full, compiled = [], []
        for i, q in enumerate(queries):
            l, r = kb.bank.from_nested(q.left), kb.bank.from_nested(q.right)
            joins_r = kb.cmp.th.nf(kb.expand(l)) == kb.cmp.th.nf(kb.expand(r))
            joins_full = kb.nf(l) == kb.nf(r)
            if (joins_r or joins_full) and not q.equal:
                raise ValueError(f"{world} {scope} joined an independently false equality")
            if joins_r:
                compiled.append(i)
            if joins_full:
                full.append(i)
        out[scope] = {"FULL": full, "R": compiled}
    return {"soundness": audit, "workloads": out}


def subsumes(law, old):
    def match(pattern, term, substitution):
        if isinstance(pattern, int):
            return substitution.setdefault(pattern, term) == term
        return (not isinstance(term, int) and pattern[0] == term[0] and len(pattern) == len(term)
                and all(match(a, b, substitution) for a, b in zip(pattern[1:], term[1:])))

    for l, r in [(old["lhs"], old["rhs"]), (old["rhs"], old["lhs"])]:
        substitution = {}
        if match(law["lhs"], l, substitution) and match(law["rhs"], r, substitution):
            return True
    return False


def consolidation(world, parent, bootstrap, final, generated):
    _, _, bank, _ = bank_world(world, [])

    def key(law):
        return bank.canonical_law(bank.from_nested(law["lhs"]), bank.from_nested(law["rhs"]))

    before = {key(law) for _, law in active_primitive(bootstrap["laws"])}
    after = {key(law) for _, law in active_primitive(final["laws"])}
    archived = {}
    for i, law in active_primitive(parent["laws"]):
        archived.setdefault(key(law), (i, law))
    covers = []
    for i, law in generated:
        hits = [(j, key_) for key_, (j, old) in archived.items()
                if key_ != key(law) and subsumes(law, old)]
        if len(hits) >= 2:
            covers.append({"new_law_index": i, "parent_indices": [j for j, _ in hits],
                           "demoted_during_continuation": [j for j, k in hits
                                                           if k in before and k not in after]})
    return covers


def hall_diagnose(line):
    table = hall_table()
    witness = hall_counterexamples(table)
    sem = IndependentSemantics(len(table), [("f", 2, table)], [])

    def limited_witness(l, r):
        vs = sorted(variables(l) | variables(r))
        if len(vs) <= 4:
            return witness(l, r)
        if len(vs) != 5:
            return None

        def substitute(term, a, b):
            if isinstance(term, int):
                return b if term == a else term
            return [term[0], *(substitute(x, a, b) for x in term[1:])]

        for a, b in combinations(vs, 2):
            found = witness(substitute(l, a, b), substitute(r, a, b))
            if found is not None:
                env = found + [0] * (max(vs) + 1 - len(found))
                env[a] = env[b]
                if sem.val(l, env) == sem.val(r, env):
                    raise ValueError("Lifted Hall violation failed independent pointwise verification")
                return env
        return None

    checks = {}
    for ref in ("ancestor", "parent"):
        snapshot = line[ref]
        equations = [a for key in ("laws", "R", "bridges") for a in snapshot[key]]
        admissible = True
        result = {"status": "verified_model", "equations": len(equations)}
        for a in equations:
            l, r = a["lhs"], a["rhs"]
            if not primitive(l) or not primitive(r):
                admissible = False
                continue
            if len(variables(l) | variables(r)) > 4:
                admissible = False
            counter = limited_witness(l, r)
            if counter is not None:
                result = {"status": "refuted_reference", "law": a, "witness": counter}
                break
        else:
            if not admissible:
                result["status"] = "unverified_reference"
        checks[ref] = result
    return checks, limited_witness


def sizes(snap):
    return {"active_E": sum(a["kind"] == "axiom" and a["origin"] != "def" for a in snap["laws"]),
            "lemmas": sum(a["kind"] == "lemma" for a in snap["laws"]),
            "R": len(snap["R"]), "M": len(snap["bridges"]), "concepts": len(snap["concepts"])}


def assess_lineage(job, workloads):
    start = process_time_ns()
    world = job["world"]
    line = job["inputs"]
    parent = line["parent"]
    cache = {}

    def checked(snap):
        relevant = {k: snap[k] for k in ("laws", "R", "bridges", "concepts", "unfold")}
        for laws in relevant.values():
            if not isinstance(laws, list):
                raise ValueError("Malformed snapshot")
        key = json.dumps(relevant, sort_keys=True)
        if key not in cache:
            cache[key] = replay(world, snap, workloads)
        return cache[key]

    baseline = {ref: checked(line[ref]) for ref in ("ancestor", "parent")}
    parent_full = {scope: set(d["FULL"]) for scope, d in baseline["parent"]["workloads"].items()}
    boot = {arm: checked(data["bootstrap"]) for arm, data in job["arms"].items()}
    occupied = parent_full["unseen"].union(*(d["workloads"]["unseen"]["FULL"] for d in boot.values()))
    true_unseen = {i for i, q in enumerate(workloads["unseen"]) if q.equal}
    eligible = true_unseen - occupied
    sixth = {i for i in true_unseen
             if 5 in (variables(workloads["unseen"][i].left) | variables(workloads["unseen"][i].right))}
    hall_reference, hall_witness = hall_diagnose(line) if world == SQUAG else ({}, None)
    arms = {}
    for arm, data in job["arms"].items():
        fin, init = data["final"], data["bootstrap"]
        frozen = checked(fin)
        generated = [(i, a) for i, a in active_primitive(fin["laws"]) if i >= len(init["laws"])]
        audit = novel_model_witnesses(world, parent, [a for _, a in generated])
        audit["law_indices"] = [i for i, _ in generated]
        hall = {}
        if hall_witness is not None and hall_reference["ancestor"]["status"] == "verified_model":
            for i, a in generated:
                counter = hall_witness(a["lhs"], a["rhs"])
                if counter is not None:
                    hall[i] = counter
        effects = {}
        for scope, rec in frozen["workloads"].items():
            full = set(rec["FULL"])
            prior = parent_full[scope]
            effects[scope] = {"lost_from_parent": sorted(prior - full),
                              "gained_over_parent": sorted(full - prior)}
        unseen = set(frozen["workloads"]["unseen"]["FULL"])
        arms[arm] = {
            "sizes_before": sizes(init), "sizes_after": sizes(fin), "bootstrap": boot[arm],
            "final": frozen, "native_level": fin["levels"], "native_events": data["summary"]["stats"],
            "novel_small_model": audit, "hall_ancestor_violations": hall,
            "consolidation": consolidation(world, parent, init, fin, generated),
            "effects": effects, "strict_unseen": sorted(unseen & eligible),
            "strict_unseen_uses_sixth": sorted(unseen & eligible & sixth),
            "allocated_cpu_ns": data["allocated_cpu_ns"], "actual_cpu_ns": data["actual_cpu_ns"],
            "setup_cpu_ns": data["setup_cpu_ns"],
        }
    return {"world": world, "seed_id": job["seed_id"], "baseline": baseline, "arms": arms,
            "hall_reference": hall_reference, "eligible_unseen": sorted(eligible),
            "unseen_uses_sixth": sorted(sixth), "parent_episode_cpu_ns": line["parent_episode_cpu_ns"],
            "evaluator_cpu_ns": process_time_ns() - start}


def run(raw, out):
    registry = json.loads(REGISTRY.read_bytes())
    config = registry["evaluation"]
    out.mkdir(parents=True, exist_ok=False)
    jobs = []
    for i, w in enumerate(registry["learning"]["worlds"]):
        workloads = {scope: sample(w, arity, config["seed"] + i * 10 + j, config["sample"])
                     for j, (scope, arity) in enumerate(config["scopes"].items())}
        dump(out / f"{w}_workload.json", {scope: [vars(q) for q in qs] for scope, qs in workloads.items()})
        for seed in registry["learning"]["seed_ids"]:
            name = f"{w}_s{seed}.json"
            jobs.append((name, json.loads((raw / name).read_bytes()), workloads))
    with ProcessPoolExecutor(max_workers=registry["learning"]["workers"]) as pool:
        pending = {pool.submit(assess_lineage, data, qs): name for name, data, qs in jobs}
        for future in as_completed(pending):
            dump(out / pending[future], future.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.raw, args.out)
