"""Descriptive analysis of recovery routes within the fork refresh."""
import argparse
from pathlib import Path
import json

from .verify import H, finite_key, native_keys, read, stable_inventory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    source = json.loads(a.report.read_bytes())
    p16 = "16"
    results = []
    for row in source["seed_results"]:
        seed = row["seed"]
        branch = read(a.raw / str(seed) / "withdraw.json.gz")
        call = branch["calls"][p16]
        _, keys = native_keys(call, branch["final_checkpoint"])
        cycle = branch["audit"][p16]["cycle"]
        active = stable_inventory(cycle, keys)
        for target in row["local"][p16]["strong"]:
            law = target["equation"]
            wanted = finite_key([law["lhs"], law["rhs"]], keys)
            if wanted not in active:
                continue
            revisions = []
            for e in branch["audit"][p16]["revision"]["decision_log"]:
                if e["action"].startswith("MODIFY_") and finite_key([e["new_lhs"], e["new_rhs"]], keys) == wanted:
                    recovered = set(target["withheld_parents"]) & set(call["minimal"]) & {
                        H.raw_key(*t) for t in e["revision_parents"]}
                    revisions.append({"event": e, "reconstructed_parents": {k: call["raw"][k] for k in sorted(recovered)}})
            results.append({"seed": seed, "native": law, "within_refresh_recovery": revisions})
    a.out.write_bytes((json.dumps({"status": "POST_HOC_DESCRIPTIVE", "cases": results},
                                  sort_keys=True, separators=(",", ":")) + "\n").encode())


if __name__ == "__main__":
    main()
