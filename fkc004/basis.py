"""Post hoc, evaluator-only direct basis membership for the SQUAG lineage."""
import argparse
import json
from pathlib import Path

from fkc001.evaluator.gt import parse
from fkc002.evaluator.assess import bank_world, known_basis
from fkc003.anchors import SQUAG

from .lineage import dump


def audit(raw):
    _, _, bank, _ = bank_world(SQUAG, [])
    basis = known_basis(SQUAG)
    canonical = [bank.canonical_law(parse(l, bank, {"f": 0}), parse(r, bank, {"f": 0}))
                 for l, r in basis]
    rows = {}
    for path in sorted(raw.glob(f"{SQUAG}_s?.json")):
        job = json.loads(path.read_bytes())
        stages = {k: job["inputs"][k] for k in ("ancestor", "parent")}
        stages.update({k: v["final"] for k, v in job["arms"].items()})
        matches = {}
        for name, snapshot in stages.items():
            active = {bank.canonical_law(bank.from_nested(a["lhs"]), bank.from_nested(a["rhs"]))
                      for a in snapshot["laws"] if a["kind"] == "axiom" and a["origin"] != "def"}
            matches[name] = [goal in active for goal in canonical]
        rows[str(job["seed_id"])] = matches
    if len(rows) != 3:
        raise ValueError("Expected three SQUAG lineages")
    return {"status": "post hoc evaluator-only", "basis": basis, "direct_membership": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    dump(args.out, audit(args.raw))
