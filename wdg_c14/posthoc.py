"""Descriptive trace audit of graph size and exact affine parents, with no new actions."""
import gzip
import json
from pathlib import Path
from statistics import mean

from wdg01a.common import encode
from wdg_c14.world import FAMILIES, World, design


OUT = Path(__file__).resolve().parent/"evidence"


def rows(family):
    return json.loads(gzip.decompress((OUT/f"{family}_primary.json.gz").read_bytes()))


def main():
    family_stats = {}
    for family in FAMILIES:
        exact, recovered, selected, truth, terminals, coefficient_counts = [], 0, 0, 0, 0, []
        for row in rows(family):
            physical = World(design(row["index"]))
            count = 0
            for a,g in enumerate(row["graph"]["supports"]):
                for j,support in enumerate(g):
                    chosen = set(support)
                    physical_support = {i for i,w in enumerate(physical.weights[a][j]) if w != 0}
                    count += 1 + 2*len(chosen)
                    if family == "affine":
                        exact.append(chosen == physical_support)
                        recovered += len(chosen & physical_support)
                        selected += len(chosen)
                        truth += len(physical_support)
            coefficient_counts.append(count)
            terminals += len(row["analysis_audit"])
        family_stats[family] = {"mean_learned_graph_coefficients": mean(coefficient_counts),
             "dense_transition_coefficients": 3*4*(1+2*4), "sealed_initial_cases": terminals}
        if exact:
            family_stats[family] |= {"exact_affine_parent_nodes": sum(exact), "affine_nodes": len(exact),
                 "affine_parent_precision": recovered/selected, "affine_parent_recall": recovered/truth}
    with (OUT/"descriptive_relation_audit.json").open("xb") as f:
        f.write(encode(family_stats)+b"\n")
    print(json.dumps(family_stats,indent=2))


if __name__ == "__main__":
    main()
