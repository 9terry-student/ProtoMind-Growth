"""PGC-006 feasibility check (exploratory, no decision role, no lifetime after the fork): can the
parent atoms at the fork be grouped into disjoint lineage units, i.e. a parent atom together with
all its acquired first-construction descendants, and split into two matched halves with targets?

Rules, fixed before any world was examined:
- closure(p) = {p} | {acquired a : p is a first-construction ancestor of a}, for each parent atom p.
- merge rule: units are the connected components of parent atoms whose closures intersect.
- exclude rule: a unit is a parent atom whose closure meets no other closure; the other parent
  atoms and their closures stay in every arm, and their children are unscored.
- A half withdraws every atom of its units' closures and drops the distinct non-explanation
  candidates built on any of them. Its targets are the open children all of whose parent links lie
  in the half's parent atoms; the other children are unscored.
- The eight PGC-005 imbalances, with atoms and size taken over the withdrawn closure atoms,
  tolerance 0.35. Among splits with both target groups non-empty and within tolerance: the most
  targets, then the smaller largest imbalance. Also reported: the same with equal withdrawn atom
  counts (equal library size in arms without replacement atoms).
- A world is usable when that split exists and both halves have at least 2 targets. The comparison
  is judged practicable at this fork if at least 2/3 of the worlds are usable under a rule and the
  usable worlds have at least 6 targets on average.

Usage: python -m pgc.design_lineage pgc/results/pgc006_design --save pgc/results/pgc006_feasibility.json
"""

import argparse
import glob
import itertools
import json
import os

from .evaluate import HIER_LEVEL_HORIZON, SPLIT_TOLERANCE, _mean, _rel

MIN_TARGETS = 2
USABLE_SHARE = 2 / 3
MIN_MEAN_TARGETS = 6
RULES = ("merge", "exclude")
VARIANTS = ("tolerance", "equal_atoms")


def closures(doc):
    ancestors = {int(a): set(s) for a, s in doc["acquired"].items()}
    return {int(p): {int(p)} | {a for a, s in ancestors.items() if int(p) in s} for p in doc["parents"]}


def units(doc, rule):
    """[(parent atoms, withdrawn atoms)] in order of the smallest parent atom."""
    cl = closures(doc)
    ps = sorted(cl)
    if rule == "exclude":
        return [([p], cl[p]) for p in ps if not any(cl[p] & cl[q] for q in ps if q != p)]
    root = {p: p for p in ps}

    def find(p):
        while root[p] != p:
            p = root[p]
        return p

    for p, q in itertools.combinations(ps, 2):
        if cl[p] & cl[q]:
            root[find(q)] = find(p)
    groups = {}
    for p in ps:
        groups.setdefault(find(p), []).append(p)
    return [(g, set().union(*(cl[p] for p in g))) for g in sorted(groups.values())]


def best_split(doc, us, equal_atoms):
    links = {int(c): set(s) for c, s in doc["links"].items()}
    ph = {p["pid"]: p for p in doc["phenomena"]}
    size = {int(a): m["size"] for a, m in doc["acquired_meta"].items()}
    hyps = [(set(r[3]), r[1], r[2]) for r in doc["candidates_built_on_acquired"]]

    def level(c):
        p = ph[c]
        return p["level"] if p["level"] is not None else HIER_LEVEL_HORIZON[p["arity"]] + 1

    best = None
    for assign in itertools.product((0, 1, 2), repeat=len(us)):
        ia = [i for i, g in enumerate(assign) if g == 1]
        ib = [i for i, g in enumerate(assign) if g == 2]
        if not ia or not ib or ia[0] > ib[0]:
            continue
        pa, pb = (set().union(*(set(us[i][0]) for i in ix)) for ix in (ia, ib))
        wa, wb = (set().union(*(us[i][1] for i in ix)) for ix in (ia, ib))
        if equal_atoms and len(wa) != len(wb):
            continue
        ta = sorted(c for c, s in links.items() if s <= pa)
        tb = sorted(c for c, s in links.items() if s <= pb)
        if not ta or not tb:
            continue
        ha = [h for h in hyps if h[0] & wa]
        hb = [h for h in hyps if h[0] & wb]
        imbalance = {
            "atoms": _rel(len(wa), len(wb)),
            "atom_size": _rel(sum(size[a] for a in wa), sum(size[a] for a in wb)),
            "hypotheses": _rel(len(ha), len(hb)),
            "hypothesis_size": _rel(_mean([h[1] for h in ha]), _mean([h[1] for h in hb])),
            "hypothesis_depth": _rel(_mean([h[2] for h in ha]), _mean([h[2] for h in hb])),
            "targets": _rel(len(ta), len(tb)),
            "target_level": _rel(_mean([level(c) for c in ta]), _mean([level(c) for c in tb])),
            "target_depth": _rel(_mean([ph[c]["depth"] for c in ta]), _mean([ph[c]["depth"] for c in tb])),
        }
        worst = max(imbalance.values())
        if worst > SPLIT_TOLERANCE:
            continue
        key = (-(len(ta) + len(tb)), worst, ia, ib)
        if best is None or key < best[0]:
            best = (key, {"units_A": ia, "units_B": ib, "atoms_A": sorted(wa), "atoms_B": sorted(wb),
                          "targets_A": ta, "targets_B": tb, "hypotheses_A": len(ha), "hypotheses_B": len(hb),
                          "unscored": sorted(set(links) - set(ta) - set(tb)), "largest_imbalance": worst,
                          "imbalance": imbalance})
    return best[1] if best else None


def world(doc):
    cl = closures(doc)
    ps = sorted(cl)
    links = {int(c): set(s) for c, s in doc["links"].items()}
    out = {"seed": doc["seed"], "library": doc["library"], "acquired": len(doc["acquired"]),
           "parent_atoms": len(ps), "children": len(links),
           "closure_sizes": {str(p): len(cl[p]) for p in ps},
           "overlapping_pairs": [[p, q] for p, q in itertools.combinations(ps, 2) if cl[p] & cl[q]]}
    for rule in RULES:
        us = units(doc, rule)
        r = {"units": [[g, sorted(w)] for g, w in us],
             "units_with_own_targets": sum(1 for g, _ in us if any(s <= set(g) for s in links.values()))}
        for v in VARIANTS:
            sp = best_split(doc, us, v == "equal_atoms")
            r[v] = sp
            r[v + "_usable"] = sp is not None and min(len(sp["targets_A"]), len(sp["targets_B"])) >= MIN_TARGETS
        out[rule] = r
    return out


def summarize(worlds):
    out = {}
    for rule in RULES:
        for v in VARIANTS:
            ok = [w for w in worlds if w[rule][v + "_usable"]]
            n_targets = [len(w[rule][v]["targets_A"]) + len(w[rule][v]["targets_B"]) for w in ok]
            mean_targets = _mean(n_targets)
            out[f"{rule}/{v}"] = {"usable": len(ok), "worlds": len(worlds),
                                  "usable_seeds": [w["seed"] for w in ok], "targets": n_targets,
                                  "mean_targets": mean_targets,
                                  "practicable": len(ok) >= USABLE_SHARE * len(worlds) and mean_targets >= MIN_MEAN_TARGETS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design_dir")
    ap.add_argument("--save")
    args = ap.parse_args()
    docs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(args.design_dir, "*.json")))]
    worlds = [world(d) for d in docs]
    out = {"rules": {"tolerance": SPLIT_TOLERANCE, "min_targets": MIN_TARGETS, "usable_share": USABLE_SHARE,
                     "min_mean_targets": MIN_MEAN_TARGETS},
           "summary": summarize(worlds), "worlds": worlds}
    if args.save:
        with open(args.save, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
