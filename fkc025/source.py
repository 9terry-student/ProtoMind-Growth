"""Authenticated extensional and generative interfaces to native knowledge."""
from hashlib import sha256
from io import BytesIO
from itertools import permutations,product
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from fkc004.lineage import ROOT
from fkc018.source import inherited as archived_fields
from fkc018.theory import members
from fkc023.graph import Representation
from fkc024.source import generative

PHASE = Path(__file__).parent
E1 = json.loads((PHASE/"registry/E1_UNIFORM_REFINEMENT.json").read_bytes())
P = E1["parameters"]
Q = json.loads((PHASE/"registry/E2_KNOWLEDGE_CONTINUATION.json").read_bytes())["parameters"]


def prior_evidence():
    data = (ROOT/"fkc024/results/run.zip").read_bytes()
    if sha256(data).hexdigest()!=E1["fkc024_native_sha256"]:
        raise ValueError("Unauthenticated FKC-024 input")
    with ZipFile(BytesIO(data)) as f:
        return json.loads(f.read("native.json"))["extensional"]


def native_fields(k):
    rng = Random(P["strata_seed"])
    strata = {"binary_with_fill":[],"binary_without_fill":[],"nonbinary":[]}
    for r in prior_evidence():
        result = r["result"]
        name = ("nonbinary" if result["extra"] is not None else
                "binary_with_fill" if result["certified_completion"] else "binary_without_fill")
        strata[name].append(r["type"])
    wanted = {m:tag for tag,rows in strata.items()
              for m in rng.sample(sorted(rows),P["extensional_per_stratum"])}
    old = archived_fields()
    grid = list(product(range(k),repeat=4))
    order = {row:i for i,row in enumerate(grid)}
    remaps = [(axes,[order[tuple(row[i] for i in axes)] for row in grid]) for axes in permutations(range(4))]
    located = {}
    for f in old["rules"]:
        obs = list(members(int(f["observations"],16)))
        normalized,axes = min((sum(1<<mapping[i] for i in obs),p) for p,mapping in remaps)
        code = format(normalized,"x")
        if code in wanted and code not in located:
            positions = [old["context"][f["columns"][i]] for i in axes]
            located[code] = {"id":"relation_"+code,"kind":"extensional","stratum":wanted[code],
                             "field":[grid[j] for j in positions],"mask":code}
    if set(located)!=set(wanted):
        raise ValueError("A sampled native relation has no recorded generating field")
    all_points = list(product(range(k),repeat=P["rank"]))
    return [located[q] for q in sorted(located)]+[
        {"id":f"generated_{seed}","kind":"generative","field":[all_points[i] for i in
           sorted(Random(seed).sample(range(len(all_points)),P["observation_width"]))]}
        for seed in P["generative_seeds"]]


def learned_law():
    return next(x for x in generative()["prior"] if x["status"]=="certified_conjunction")


def adapter(k,primitive,spec,law):
    if spec["kind"]=="extensional":
        grid = list(product(range(k),repeat=len(spec["field"])))
        rows = [grid[i] for i in members(int(spec["mask"],16))]

        def witness(pins):
            return any(all(row[i]==v for i,v in pins.items()) for row in rows)

        return witness

    graph = Representation(k,primitive,spec["field"],law)

    def generated(pins):
        locations = sorted(pins)
        return graph.query(locations,[pins[i] for i in locations])["status"]=="member"

    return generated
