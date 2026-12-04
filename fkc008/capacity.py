"""Exact hypothetical capacity of every nonredundant late candidate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops
from fkc005.headroom import primitive_ops, reach
from fkc007.abstraction_readout import variables
from fkc007.readout import vector_oracle

from .trajectory import PHASE, WORLD


def audit(row, archive):
    start = process_time_ns()
    i = row["seed_id"]
    with ZipFile(archive) as z:
        parent = json.loads(z.read(f"development/s{i}.json"))["arms"]["CARRY"][-1]["final"]
    k, prims = make_prims(WORLD)
    base = primitive_ops(prims)
    ops = base + learned_ops(parent, len(base))
    before5, _, _ = reach(k, 5, ops, 2)
    before6, _, _ = reach(k, 6, ops, 2)
    primitive6, _, _ = reach(k, 6, base, 4)
    found = []
    for candidate in row["candidates"]:
        if "size" not in candidate:
            continue
        body = candidate["body"]
        n = len(variables(body))
        table = vector_oracle(k, n, ops)(body)
        temp = ops + ([(0, table[:1])] if len(set(table)) == 1 else [(n, table)])
        live, _, _ = reach(k, 5, temp, 2)
        wide, _, _ = reach(k, 6, temp, 2)
        gain5 = live.keys() - before5.keys()
        gain6 = wide.keys() - before6.keys()
        refs = gain6 & primitive6.keys()
        witnesses = {}
        for arity, gained, entries in ((5, gain5, live), (6, refs or gain6, wide)):
            if not gained:
                continue
            value = min(gained)
            cost, term = entries[value]
            if vector_oracle(k, arity, temp)(term).tobytes() != value:
                raise ValueError("Independent capability witness failed")
            witnesses[str(arity)] = {"function": value.hex(), "term": term, "cost": cost}
        found.append({"rank": candidate["rank"], "body": body, "original_score": candidate["original_score"],
                      "future_score": candidate["future_score"], "gain5": len(gain5), "gain6": len(gain6),
                      "gain6_reference": len(refs), "witnesses": witnesses})
    return {"seed_id": i, "candidates": found, "assessment_cpu_ns": process_time_ns() - start}


def compare(archive, diagnostic):
    cfg = json.loads((PHASE / "registry/D2_CAPACITY.json").read_bytes())
    for path, key in ((archive, "e1_sha256"), (diagnostic, "d1_sha256")):
        if sha256(path.read_bytes()).hexdigest() != cfg[key]:
            raise ValueError(f"Unregistered diagnostic source {path}")
    rows = json.loads(diagnostic.read_bytes())["rows"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        return {"rows": list(pool.map(audit, rows, [archive] * len(rows)))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("diagnostic", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    dump(args.out, compare(args.archive, args.diagnostic))
