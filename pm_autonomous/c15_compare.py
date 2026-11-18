"""Compare independently generated Cycle 15 V2 fixture outputs."""

import argparse
import math
from pathlib import Path

from .core import atomic_write_json, load_json, sha_file


REL_TOL, ABS_TOL = 1e-7, 1e-10


def verify(executor, reviewer):
    source_names = ("raw.json", "predictions.json", "metrics.json")
    peer_names = ("raw.json", "reviewer_v2.py", "reviewer_predictions.json", "reviewer_metrics.json")
    source_hashes = {name: sha_file(executor / name) for name in source_names}
    peer_hashes = {name: sha_file(reviewer / name) for name in peer_names}
    if source_hashes["raw.json"] != peer_hashes["raw.json"]:
        raise ValueError("reviewer did not receive the same raw data")
    report = {"atol": ABS_TOL, "rtol": REL_TOL, "max_absolute_error": 0.0, "max_error_path": None,
              "numeric_count": 0, "other_count": 0, "violations": [],
              "executor_sha256": source_hashes, "reviewer_sha256": peer_hashes}

    def compare(a, b, label):
        if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            for key in a:
                compare(a[key], b[key], f"{label}.{key}")
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for index, pair in enumerate(zip(a, b, strict=True)):
                compare(*pair, f"{label}[{index}]")
        elif type(a) in (int, float) and type(b) in (int, float):
            report["numeric_count"] += 1
            distance = abs(a-b)
            if distance > report["max_absolute_error"]:
                report["max_absolute_error"] = distance
                report["max_error_path"] = label
            if not math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL):
                report["violations"].append(label)
        else:
            report["other_count"] += 1
            if type(a) is not type(b) or a != b:
                report["violations"].append(label)

    predictions = load_json(executor / "predictions.json")
    compare(predictions, load_json(reviewer / "reviewer_predictions.json"), "predictions")
    rows = load_json(executor / "metrics.json")["worlds"]
    peers = load_json(reviewer / "reviewer_metrics.json")["worlds"]
    inputs = load_json(executor / "raw.json")["worlds"]
    for row, peer, raw in zip(rows, peers, inputs, strict=True):
        name = row["id"]
        compare(name, peer["id"], "world")
        compare(name, raw["id"], "world")
        for arm, metrics in row["one"].items():
            compare({k: metrics[k] for k in ("r4", "remove", "shuffle", "validation")},
                    peer["one"][arm], f"{name}.one.{arm}")
        for arm, metrics in row["two"].items():
            trace = load_json(executor / name / f"two-{arm}.json")["trace"]
            other = peer["two"][arm]
            common = {k: metrics[k] for k in ("pre", "post")}
            common.update(b_recall=metrics["b_revalidation_recall"],
                          c_unnecessary_selected=metrics["unneeded_C_refit"],
                          c_unnecessary_changed=metrics["unneeded_C_update"],
                          approved=[d["node"] for d in trace["decisions"] if d["accepted"]],
                          validation_losses=[
                              {"node": d["node"], "old_mse": d["prior_mse"],
                               "proposed_mse": d["proposed_mse"]} for d in trace["decisions"]
                          ])
            compare(common, {k: other[k] for k in common}, f"{name}.two.{arm}")
        compare([r[0] for r in raw["two"]["archive"]], peer["two_detector"]["archive_ids"], f"{name}.archive")
        compare(raw["two"]["events"], peer["two_detector"]["event_ids"], f"{name}.events")
    report["status"] = "MATCH" if not report["violations"] else "MISMATCH"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("executor", "reviewer", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = verify(args.executor, args.reviewer)
    atomic_write_json(args.output, report)
    return 0 if report["status"] == "MATCH" else 1


if __name__ == "__main__":
    raise SystemExit(main())
