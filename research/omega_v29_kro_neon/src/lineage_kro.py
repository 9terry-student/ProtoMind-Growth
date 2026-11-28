"""Functional knowledge lineage of every CRG main lifetime (pre-opening archive and each condition's final archive).
python lineage_kro.py kroMain001 > ../reports/lineage_v29.json
"""
import json
import sys
from collections import Counter

import analyze_kro as A


def main(run):
    data = A.load(run)
    out = {"run": run, "roots": {}}
    agg = {c: Counter() for c in [A.K1] + A.CONDS}
    for (arm, root), d in sorted(data.items()):
        if arm != "CRG":
            continue
        pre = d["pre"]["archive"]
        rec = {"pre": pre, "conditions": {}}
        for c, rc in d["conditions"].items():
            arch = rc["archive"]
            parents_used = Counter(tuple(p) for e in rc["events"] if e["action"] == "SPAWN_REVISION" for p in e["parents"])
            new = [a for a in arch if tuple(a["key"]) not in {tuple(p["key"]) for p in pre}]
            rec["conditions"][c] = {"final_archive": arch, "new_certified": new,
                                    "parent_use_counts_post": {f"{k[0]}_{k[1]}": v for k, v in parents_used.items()},
                                    "max_depth": max([a["depth"] for a in arch], default=-1)}
            agg[c]["roots"] += 1
            agg[c]["new_certified"] += len(new)
            agg[c]["new_depth2plus"] += sum(a["depth"] >= 2 for a in new)
            agg[c]["new_depth3"] += sum(a["depth"] >= 3 for a in new)
            agg[c]["new_with_parents"] += sum(bool(a["parents"]) for a in new)
            agg[c]["post_spawns_using_depth2_parent"] += sum(
                1 for e in rc["events"] if e["action"] == "SPAWN_REVISION"
                for p in e["parents"] if any(tuple(a["key"]) == tuple(p) and a["depth"] == 2 for a in arch))
        out["roots"][root] = rec
    out["aggregate"] = {c: dict(v) for c, v in agg.items()}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
