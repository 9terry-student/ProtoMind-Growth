"""Registered paired E2 readout, including zero-detection and capability retention."""
import argparse
import json
from pathlib import Path

from .live import REGISTRY


def summarize(path):
    config = json.loads(REGISTRY.read_bytes())
    out = {"execution": json.loads((path / "execution.json").read_bytes()), "worlds": {}}
    favor = {"FULL_M": [], "NO_PRIOR_M": []}
    for world in config["instances"]:
        rows = []
        for s in range(3):
            result = json.loads((path / f"{world}_s{s}.json").read_bytes())
            row = {}
            for arm, data in result["arms"].items():
                row[arm] = {"models_excluded": data["novelty"]["models_excluded"],
                            "initial_models": data["novelty"]["initial_models"],
                            "novel_laws_detected": data["novelty"]["laws_with_witness"],
                            "new_laws": len(data["new_laws"]),
                            "terms_examined": data["trace"]["level"]["terms"],
                            "probe_cpu_ns": data["probe_cpu_ns"],
                            "restore_cpu_ns": data["restore_cpu_ns"],
                            "replay": {scope: {key: len(value) for key, value in counts.items()}
                                       for scope, counts in data["replay"].items()}}
            row["delta_excluded_full_minus_no_prior"] = (
                sum(row["FULL_M"]["models_excluded"].values())
                - sum(row["NO_PRIOR_M"]["models_excluded"].values()))
            row["both_zero"] = all(not any(row[a]["models_excluded"].values()) for a in favor)
            rows.append(row)
        if world in config["primary_instances"]:
            if all(row["delta_excluded_full_minus_no_prior"] > 0 for row in rows):
                favor["FULL_M"].append(world)
            if all(row["delta_excluded_full_minus_no_prior"] < 0 for row in rows):
                favor["NO_PRIOR_M"].append(world)
        out["worlds"][world] = rows
    out["registered_readout"] = {k: {"worlds_favoring": v, "pilot_signal": len(v) >= 2}
                                 for k, v in favor.items()}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = summarize(args.raw)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["registered_readout"]))
