"""Measure learner-side recovery and higher-order opportunity without external cases."""
import argparse
from pathlib import Path

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc013.properties import evaluate

from .horn import build, compose, literals
from .recovery import repr_update
from .source import WORLD, evidence, precedents


def pilot():
    result = []
    k, prims = make_prims(WORLD)
    for i, _, row in precedents():
        ops, histories = evidence(row)
        _, full, split = repr_update(k, prims, ops, row["predicates"])
        # Pilot only counts opportunity and never checks an unseen operator.
        truth = evaluate(k, prims, full, ops)
        subjects, masks = literals(full, ops, truth, 3)
        unary, binary, total = build(subjects, masks, ops, 2, 10000)
        result.append({"seed_id": i, "new_evidence_rows": sum(len(x["bindings"]) for x in histories)
                       - sum(len(x["bindings"]) for x in row["sources"]),
                       "archived_atoms": len(row["predicates"]), "recoverable_atoms": len(split),
                       "old_nonconstant_class_splits": sum(x["type"] == "SPLIT" for x in split),
                       "ternary_subjects": len(subjects), "unary_rules": len(unary),
                       "irreducible_binary_implications": total, "possible_chains": len(compose(unary,binary,10000))})
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    dump(p.parse_args().out,pilot())
