"""Post-lock replay of exact same-round erase_lift ancestry."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
from time import process_time, perf_counter
from unittest.mock import patch

from . import verify as locked


def one_constant_lifts(term, fresh):
    if type(term) is int:
        yield fresh
    elif locked.V.is_app(term):
        for left in one_constant_lifts(term[0], fresh):
            yield left, term[1]
        for right in one_constant_lifts(term[1], fresh):
            yield term[0], right


def validated_projection(probe):
    corrected = deepcopy(probe)
    b = probe["basis"]
    verified = Counter()
    for arm in ("full", "withdraw", "matched"):
        known = set(probe[arm].get("input_red", [locked.raw_key(*r[:2]) for r in b["red"]]))
        known.update(locked.raw_key(*p) for p in b["bal"])
        laws = probe[arm]["raw"]
        checked = set()

        def replay(k, pending):
            if k in checked:
                return
            locked.require(k not in pending, "same-round dependency cycle")
            law = laws[k]
            parents = [locked.raw_key(*p) for p in law["parent_laws"]]
            for parent in set(parents) - known:
                locked.require(parent in laws, "same-round parent not certified in this arm")
                replay(parent, pending | {k})
                parent_law = laws[parent]
                locked.require(law["source"] == parent_law["source"] == "erase_lift" and
                               law["round_discovered"] == parent_law["round_discovered"] and len(parents) == 1,
                               "unsupported same-round ancestry")
                l, r = (locked.V.T(parent_law[f]) for f in ("lhs", "rhs"))
                fresh = ("V", 1 + max(locked.V.tvars(l) | locked.V.tvars(r), default=-1))
                possibilities = {locked.canonical(u, r) for u in one_constant_lifts(l, fresh)}
                locked.require(locked.norm(law) in possibilities, "invalid same-round erase edge")
                verified[arm] += 1
            corrected[arm]["raw"][k]["parent_laws"] = [p for p in law["parent_laws"] if locked.raw_key(*p) in known]
            checked.add(k)

        for k in laws:
            replay(k, set())
    return corrected, dict(verified)


def controls(records):
    origin = next(p for r in records for p in r["arms"]["ERE"]["probes"].values()
                  if validated_projection(p)[1])
    which, child = next((n, k) for n in ("full", "withdraw", "matched")
                        for k, v in origin[n]["raw"].items()
                        if origin[n]["raw"][k]["parent_laws"] != validated_projection(origin)[0][n]["raw"][k]["parent_laws"])
    passed = []
    for tag in ("missing", "cycle", "malformed"):
        changed = deepcopy(origin)
        node = changed[which]["raw"][child]
        if tag == "missing":
            node["parent_laws"] = [[["V", 100], ["V", 101]]]
        elif tag == "cycle":
            node["parent_laws"] = [[node["lhs"], node["rhs"]]]
        else:
            node["rhs"] = ["V", 222]
        try:
            validated_projection(changed)
        except ValueError as exc:
            passed.append([tag, str(exc)])
        else:
            raise ValueError(f"Accepted malformed diagnostic control {tag}")
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    wall, cpu = perf_counter(), process_time()
    plan = json.loads((locked.HERE / "registry/CONFIRMATORY.json").read_bytes())
    for n, digest in plan["code_sha256"].items():
        locked.require(locked.sha256((locked.HERE.parent / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                       == digest, "locked code changed")
    records = [json.loads(gzip.decompress((a.folder / f"seed_{seed}.json.gz").read_bytes())) for seed in plan["seeds"]]
    locked.require([d["seed"] for d in records] == plan["seeds"] and
                   all(r["mode"] == "confirmatory" for r in records), "seed scope changed")
    passed = controls(records)
    original = locked.assess_probe

    def check(probe, cycle, removed, db):
        projection, edges = validated_projection(probe)
        result = original(projection, cycle, removed, db)
        return {**result, "verified_same_round_edges": edges}

    with patch.object(locked, "assess_probe", check):
        results = [locked.assess(data, plan) for data in records]
    payload = {"status": "DIAGNOSTIC_ONLY", "locked_integrity": "FAILED_WITHHELD",
               "negative_controls": passed, "results": results,
               "timing": {"cpu_s": process_time() - cpu, "wall_s": perf_counter() - wall}}
    with a.out.open("xb") as f:
        f.write(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode() + b"\n")
    print([(r["seed"], [(p, len(q["candidates"]), q["verified_same_round_edges"])
                      for p, q in r["arms"]["ERE"]["probes"].items()]) for r in results])


if __name__ == "__main__":
    main()
