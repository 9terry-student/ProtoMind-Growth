"""Measure opportunity without constructing or testing rewrite schemas."""
import argparse
import json
from pathlib import Path
from random import Random

from fkc004.lineage import dump

from .terms import Exact, random_term, replace, sites

PHASE = Path(__file__).parent
P = json.loads((PHASE / "registry/P0_NEIGHBORHOOD.json").read_bytes())


def neighborhood(exact, rank, term):
    return {exact.evaluate(replace(term, path, other)) for path, value in sites(term)
            if isinstance(value, int) for other in range(rank) if other != value}


def pilot(seed):
    rank = P["rank"]
    exact = Exact(P["world"], rank)
    rng = Random(seed)
    representatives = {}
    for _ in range(P["random_terms"]):
        term = random_term(rng, rank, rng.randint(1, P["maximum_nodes"]))
        signature = exact.evaluate(term)
        pair = representatives.setdefault(signature, [])
        if len(pair) < 2 and term not in pair:
            pair.append(term)
    differences = []
    for pair in representatives.values():
        if len(pair) == 2:
            differences.append(len(neighborhood(exact, rank, pair[0]) ^ neighborhood(exact, rank, pair[1])))
    return {"seed": seed, "observed": len(representatives), "paired": len(differences),
            "informative": sum(n > 0 for n in differences), "symmetric_difference_total": sum(differences),
            "paid_products": exact.calls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    dump(args.out, [pilot(i) for i in P["seeds"]])
