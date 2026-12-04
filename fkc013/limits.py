"""Bound what the existing property language can discriminate on frozen panels."""
import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.headroom import primitive_ops
from fkc007.abstraction import shallow_terms
from fkc007.readout import vector_oracle

from .properties import syntax
from .readout import predicates
from .source import PHASE, WORLD


REG = PHASE / "registry/D1_SIGNATURE_LIMITS.json"


def full_signatures(k, prims, operators):
    signatures = {}
    for j, op in operators.items():
        arity = op["arity"]
        bank, _, _ = syntax(k, [(str(i),r,t) for i,(r,t) in enumerate(prims)], arity)
        fingerprint = []
        for maximum, m in ((2, 2),(1, 3)):
            terms = sorted({t for t in shallow_terms(bank,m) if bank.size[t] <= maximum},
                           key=lambda t: bank.key[t])
            oracle = vector_oracle(k,m,prims+[(arity,op["table"])])
            classes = {}
            values = (oracle(bank.to_nested(t)).tobytes() for t in terms)
            fingerprint.append(tuple(classes.setdefault(v,len(classes)) for v in values))
        signatures[j] = tuple(fingerprint)
    return signatures


def mix(rows, ids):
    groups = defaultdict(list)
    for line in rows:
        key = line["family_index"], tuple(ids[s] for s in line["binding"])
        groups[key].append(line)
    heterogeneous = []
    for group in groups.values():
        n = sum(x["valid"] for x in group)
        if 0 < n < len(group):
            heterogeneous.append((group,n))
    witness = None
    if heterogeneous:
        group, _ = heterogeneous[0]
        valid = next(x for x in group if x["valid"])
        invalid = next(x for x in group if not x["valid"])
        witness = {"family_index": valid["family_index"], "true_binding": valid["binding"],
                   "false_binding": invalid["binding"]}
    return {"cases":len(rows), "cells":len(groups), "mixed_cells":len(heterogeneous),
            "cases_in_mixed_cells":sum(len(g) for g,_ in heterogeneous),
            "unavoidable_errors":sum(min(n,len(g)-n) for g,n in heterogeneous),
            "positives_in_mixed_cells":sum(n for _,n in heterogeneous), "witness":witness}


def run(learner, evaluated):
    cfg = json.loads(REG.read_bytes())
    source, data = learner.read_bytes(), evaluated.read_bytes()
    if (sha256(source).hexdigest() != cfg["learner_archive_sha256"] or
            sha256(data).hexdigest() != cfg["assessment_sha256"]):
        raise ValueError("Unregistered D1 input")
    with ZipFile(BytesIO(source)) as z:
        archive = json.loads(z.read("e1.json"))["rows"]
    independent = json.loads(data)["seeds"]
    out = []
    k, raw_prims = make_prims(WORLD)
    prims = primitive_ops(raw_prims)
    for trained, lens in zip(archive, independent, strict=True):
        start = process_time_ns()
        if trained["seed_id"] != lens["seed_id"]:
            raise ValueError("Incorrect D1 alignment")
        operators = {int(i): o for i,o in (trained["operators"] | lens["heldout_operators"]).items()}
        atoms = trained["predicates"]
        truth = predicates(operators, atoms, k, prims)
        compressed = {i: tuple(truth.get((j,i),False) for j in range(len(atoms))) for i in operators}
        full = full_signatures(k, prims, operators)
        refinement = {}
        for i,d in operators.items():
            name = d["arity"], full[i]
            if refinement.setdefault(name,compressed[i]) != compressed[i]:
                raise ValueError("The full grammar did not refine the frozen predicates")
        row = {}
        for panel, d in lens["holdout"].items():
            for subset, rows in (("all", d["ledger"]),
                                 ("two_unseen", [x for x in d["ledger"] if x["two_unseen"]])):
                row[f"{panel}_{subset}"] = {"FROZEN":mix(rows,compressed), "FULL_GRAMMAR":mix(rows,full)}
        out.append({"seed_id": lens["seed_id"], "report":row, "analysis_cpu_ns":process_time_ns()-start})
    return {"rows":out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("learner", type=Path)
    parser.add_argument("assessment", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    dump(args.out, run(args.learner,args.assessment))
