"""Phase 0 A/B before and after the completion fixes (status, active size, PC grid).
Run: python -m fkc002.analysis.compare_phase0"""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs_fkc002")


def load(d, diag):
    with open(os.path.join(ROOT, d, f"phase0_{diag}.json"), encoding="utf-8") as f:
        return {r["world"]: r for r in json.load(f)["results"]}


def row(r):
    pcs = [None if x["PC"] is None else round(x["PC"], 3) for x in r.get("decide", [])]
    return f'{r["status"]:<13} active={r.get("active")} PC={pcs} trivializing={r.get("stats", {}).get("trivializing", 0)}'


for diag in ("A", "B"):
    old, new = load("phase0", diag), load("phase0_v2", diag)
    for w in new:
        print(diag, w)
        print("   v1", row(old[w]))
        print("   v2", row(new[w]))
