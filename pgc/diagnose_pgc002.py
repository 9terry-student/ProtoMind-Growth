"""Post-hoc, exploratory diagnostics of the PGC-002 confirmatory lifetimes (no decision role).

1. Which atoms the leaves of newly established trees were, by use count and age at that time,
   and how many bits per leaf the PGC-002 frequency code, an exposure-corrected code and the
   uniform code assign to them (prequential: state at the start of the establishing period).
2. Use count, exposure and costs of the atoms the result audit found starved.
3. Where the full - gen1 difference lies by evaluator derivation depth, and how often a correct
   derived phenomenon's tree contains an atom that explains one of its parents.

Usage: python -m pgc.diagnose_pgc002 pgc/results/pgc002_confirmatory --save out.json
"""

import argparse
import collections
import glob
import json
import math
import os

from .analyze_stepping import parent_atom_use

CONDS = ("full", "gen1", "full_contrib", "gen1_contrib")
EXPOSURE_M = (1, 4, 16)
AUDIT_ATOMS = {("9408", "full_contrib"): [60, 98459], ("9408", "gen1_contrib"): [9],
               ("9401", "gen1_contrib"): [8, 74], ("9409", "full_contrib"): [91, 4]}


def leaves(t):
    if isinstance(t, list):
        return [a for x in t for a in leaves(x)]
    return [t]


def replay(core):
    """Yield (period, library, use, exposure, events of the period) with state at period start."""
    atoms = core["atoms"]
    promo = {int(a): (m.get("period", 0) if m["source"] != "primitive" else 0) for a, m in atoms.items()}
    by_p = collections.defaultdict(list)
    for e in core["events"]:
        by_p[e["period"]].append(e)
    trees, tper = {}, {}
    for p in range(1, len(core["period_logs"]) + 1):
        lib = [a for a in core["library_order"] if promo[a] < p]
        use, expo = collections.Counter(), collections.Counter()
        for pid, t in trees.items():
            lv = leaves(t)
            use.update(lv)
            for a in lib:
                if tper[pid] > promo[a]:
                    expo[a] += len(lv)
        yield p, lib, use, expo, by_p[p], promo
        for e in by_p[p]:
            if e["type"] == "establish":
                trees[e["pid"]], tper[e["pid"]] = e["tree"], p
            elif e["type"] == "retract":
                trees.pop(e["pid"], None)
                tper.pop(e["pid"], None)


def codes(lib, use, expo):
    L = len(lib)
    U = sum(use[a] for a in lib)
    out = {"uniform": {a: math.log2(L) for a in lib},
           "frequency": {a: -math.log2((use[a] + 1) / (U + L)) for a in lib}}
    for m in EXPOSURE_M:
        r = {a: (use[a] + m / L) / (expo[a] + m) for a in lib}
        z = sum(r.values())
        out[f"exposure_m{m}"] = {a: -math.log2(r[a] / z) for a in lib}
    return out


def leaf_cost(bits):
    return max(1, round(4 * (1 + bits)))


def analyse(root):
    leaf_stats = {c: collections.Counter() for c in CONDS}
    audit = []
    depth_rows = collections.defaultdict(dict)
    parent_use = {c: collections.Counter() for c in CONDS}
    for f in sorted(glob.glob(os.path.join(root, "*.json"))):
        name = os.path.basename(f)[:-5]
        seed, cond = name.split("_", 1)
        d = json.load(open(f))
        core = d["core"]
        targets = AUDIT_ATOMS.get((seed, cond), [])
        audit_rows = {a: [] for a in targets}
        S = leaf_stats[cond]
        for p, lib, use, expo, evs, promo in replay(core):
            cd = codes(lib, use, expo)
            for a in targets:
                if a in cd["uniform"]:
                    audit_rows[a].append({"period": p, "use": use[a], "exposure": expo[a],
                                          **{k: leaf_cost(v[a]) for k, v in cd.items()}})
            if p == 1:
                continue
            for e in evs:
                if e["type"] != "establish":
                    continue
                for a in leaves(e["tree"]):
                    S["leaves"] += 1
                    if use[a] == 0:
                        kind = "primitive" if promo[a] == 0 else ("fresh" if promo[a] == p - 1 else "old")
                        S[f"unused_{kind}"] += 1
                    for k, v in cd.items():
                        S[f"bits_{k}"] += v[a]
        for a, rows in audit_rows.items():
            audit.append({"seed": seed, "cond": cond, "atom": a,
                          "promoted_period": core["atoms"][str(a)].get("period"),
                          "generation": core["atoms"][str(a)].get("generation"), "by_period": rows})
        world = {w["pid"]: w for w in d["evaluator"]["world"]}
        corr = set(d["evaluator"]["score"]["correct_final"])
        depth_rows[seed][cond] = {"shallow": sum(1 for p in corr if world[p]["depth"] < 2),
                                  "deep": sum(1 for p in corr if world[p]["depth"] >= 2)}
        with_parent, used = parent_atom_use(d, set(world))
        parent_use[cond]["correct_derived"] += with_parent
        parent_use[cond]["tree_uses_parent_atom"] += used
    per_leaf = {}
    for c, S in leaf_stats.items():
        n = S["leaves"]
        per_leaf[c] = {"leaves_after_period1": n,
                       **{k: S[k] for k in ("unused_primitive", "unused_fresh", "unused_old")},
                       **{k: round(S[k] / n, 3) for k in S if k.startswith("bits_")}}
    contrasts = {}
    for a, b in (("full", "gen1"), ("full_contrib", "gen1_contrib")):
        for part in ("shallow", "deep"):
            diffs = [depth_rows[s][a][part] - depth_rows[s][b][part] for s in sorted(depth_rows)]
            contrasts[f"{a}-{b}_{part}"] = {"diffs": diffs, "wins": sum(x > 0 for x in diffs),
                                           "ties": sum(x == 0 for x in diffs),
                                           "losses": sum(x < 0 for x in diffs),
                                           "mean": sum(diffs) / len(diffs)}
    return {"status": "post-hoc exploratory; no decision role", "new_tree_leaves": per_leaf,
            "audit_atoms": audit, "depth_split": contrasts,
            "parent_atom_use": {c: dict(v) for c, v in parent_use.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--save")
    args = ap.parse_args()
    out = analyse(args.root)
    text = json.dumps(out, indent=1)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(json.dumps({k: out[k] for k in ("new_tree_leaves", "depth_split", "parent_atom_use")}, indent=1))


if __name__ == "__main__":
    main()
