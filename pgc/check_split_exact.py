"""Check of the PGC-005 split choice in exact rational arithmetic (the registered code compares
float imbalances with the 0.35 tolerance, so an imbalance of exactly 7/20 could be rejected).
Recomputes the registered §2 choice from fork states written by `pgc.design_split` and compares it
with the split recorded in the confirmatory lifetimes.

Usage: python -m pgc.check_split_exact pgc/results/pgc005_fork_states pgc/results/pgc005_confirmatory --save pgc/results/pgc005_fork_states/exact_split_check.json
"""

import argparse
import glob
import itertools
import json
import os
from fractions import Fraction

from .evaluate import SPLIT_TOLERANCE, _mean, _rel
from .world import HIER_LEVEL_HORIZON

TOL = Fraction(35, 100)
assert float(TOL) == SPLIT_TOLERANCE


def rel(x, y):
    m = max(x, y)
    return abs(x - y) / m if m else Fraction(0)


def mean(xs):
    return Fraction(sum(xs), len(xs)) if xs else Fraction(0)


def choose(doc, exact):
    r, m, tol = (rel, mean, TOL) if exact else (_rel, _mean, SPLIT_TOLERANCE)
    links = {int(c): set(s) for c, s in doc["links"].items()}
    parents = sorted(int(a) for a in doc["parents"])
    size = {int(a): v["size"] for a, v in doc["parents"].items()}
    hyps = [(set(row[3]), row[1], row[2]) for row in doc["candidates_built_on_parents"]]
    ph = {p["pid"]: p for p in doc["phenomena"]}

    def level(c):
        p = ph[c]
        return p["level"] if p["level"] is not None else HIER_LEVEL_HORIZON[p["arity"]] + 1

    best, exactly_at_tolerance = None, 0
    for assign in itertools.product((0, 1, 2), repeat=len(parents)):
        a = [p for p, g in zip(parents, assign) if g == 1]
        b = [p for p, g in zip(parents, assign) if g == 2]
        if not a or not b or a[0] > b[0]:
            continue
        ta = sorted(c for c, s in links.items() if s <= set(a))
        tb = sorted(c for c, s in links.items() if s <= set(b))
        if not ta or not tb:
            continue
        ha = [h for h in hyps if h[0] & set(a)]
        hb = [h for h in hyps if h[0] & set(b)]
        imb = [r(len(a), len(b)), r(sum(size[x] for x in a), sum(size[x] for x in b)), r(len(ha), len(hb)),
               r(m([h[1] for h in ha]), m([h[1] for h in hb])), r(m([h[2] for h in ha]), m([h[2] for h in hb])),
               r(len(ta), len(tb)), r(m([level(c) for c in ta]), m([level(c) for c in tb])),
               r(m([ph[c]["depth"] for c in ta]), m([ph[c]["depth"] for c in tb]))]
        worst = max(imb)
        if exact and worst == TOL:
            exactly_at_tolerance += 1
        n = len(ta) + len(tb)
        key = ((0, -n, worst) if worst <= tol else (1, worst, -n)) + (a, b)
        if best is None or key < best[0]:
            best = (key, {"A": a, "B": b, "targets_A": ta, "targets_B": tb, "fallback": worst > tol})
    return best[1] if best else None, exactly_at_tolerance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fork_dir")
    ap.add_argument("result_dir")
    ap.add_argument("--save")
    args = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(args.fork_dir, "[0-9]*.json"))):
        doc = json.load(open(f, encoding="utf-8"))
        rec = json.load(open(os.path.join(args.result_dir, f"{doc['seed']}_split_a_control.json"), encoding="utf-8"))
        iv = rec["evaluator"]["intervention"]
        exact, at_tol = choose(doc, True)
        flt, _ = choose(doc, False)
        recorded = {k: iv[k] for k in ("A", "B", "targets_A", "targets_B", "fallback")}
        rows.append({"seed": doc["seed"],
                     "links_match_record": {str(c): sorted(s) for c, s in sorted((int(c), s) for c, s in doc["links"].items())}
                     == iv["parent_links"],
                     "assignments_exactly_at_tolerance": at_tol,
                     "float_choice_equals_record": flt == recorded, "exact_choice_equals_record": exact == recorded,
                     "exact_choice": exact})
    out = {"worlds": rows, "all_equal": all(r["links_match_record"] and r["exact_choice_equals_record"] for r in rows)}
    if args.save:
        with open(args.save, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    for r in rows:
        print(r["seed"], {k: v for k, v in r.items() if k not in ("seed", "exact_choice")})
    print("all_equal", out["all_equal"])


if __name__ == "__main__":
    main()
