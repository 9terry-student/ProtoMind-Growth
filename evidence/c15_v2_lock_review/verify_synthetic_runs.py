"""Verify two candidate bundles and summarize their science and metering."""
import argparse
import json
from pathlib import Path
from statistics import mean

from pm_autonomous import c15_lock
from pm_autonomous.core import load_json, sha_file


def verify(fresh, resumed):
    paths = {"fresh": fresh, "resumed": resumed}
    receipts = {k: load_json(p / "COMPLETE.json") for k, p in paths.items()}
    terminal = {k: sha_file(p / "METER-FINAL.json") for k, p in paths.items()}
    decisions = {k: c15_lock.audit_result(p, terminal[k]) for k, p in paths.items()}
    if (receipts["fresh"]["files"] != receipts["resumed"]["files"]
            or decisions["fresh"] != decisions["resumed"]):
        raise ValueError("fresh and resumed science evidence differ")
    intent = load_json(fresh / "INTENT.json")
    if intent != c15_lock.bindings():
        raise ValueError("recorded exact runtime and source do not match the executing checkout")
    phase_metrics = {}
    workers = receipts["fresh"]["worker_times"]
    baseline_cpu = [w["cpu_seconds"] for w in workers if w["mode"] == "baseline"]
    reference_cpu = [w["cpu_seconds"] for w in workers if w["mode"] == "reference"]
    if len(baseline_cpu) != 3*len(c15_lock.WORLD_IDS):
        raise ValueError("this receipt summary requires all baseline events to have been observed")
    for i, world in enumerate(receipts["fresh"]["worlds"]):
        unit = load_json(fresh / world / "UNIT.json")
        phase_metrics[world] = {
            "r4_ood": {arm: arm_data["r4"] for arm, arm_data in unit["one"]["arms"].items()},
            "normal": {arm: data["normal"] for arm, data in unit["two"]["arms"].items()},
            "post_regime": {arm: data["post_regime"] for arm, data in unit["two"]["arms"].items()},
            "normal_scope_changed": {arm: data["trace"]["changed_in_shared_normal_scope"]
                                     for arm, data in unit["two"]["arms"].items()},
            "baseline_cost": {arm: data["trace"] for arm, data in unit["two"]["arms"].items()
                              if arm in ("purge", "retirement")},
            "candidate_fit_cpu_seconds": {"common_reference": reference_cpu[i],
                                          "retirement": sum(baseline_cpu[3*i:3*i+2]),
                                          "purge": baseline_cpu[3*i+2]},
            "full_minus_baselines": unit["two"]["full_minus_baselines"],
        }
    keys = ("A", "B", "B_direct", "C")
    means = {arm: {node: {"prior_change": mean(w["normal"][arm]["change"][node] for w in phase_metrics.values()),
                         "new_change": mean(w["post_regime"][arm]["change"][node] for w in phase_metrics.values()),
                         "new_post": mean(w["post_regime"][arm]["post"][node] for w in phase_metrics.values())}
                   for node in keys} for arm in c15_lock.ARMS}
    historical = load_json(Path("evidence/c15_v2_candidate/METRICS.json"))
    historical_rows = {w["id"]: w for w in historical["worlds"]}
    for world, values in phase_metrics.items():
        for arm in c15_lock.ARMS[:4]:
            for phase in ("pre", "post", "change"):
                if values["post_regime"][arm][phase] != historical_rows[world]["two"][arm][phase]:
                    raise ValueError(f"factorial historical post scoring changed: {world} {arm} {phase}")
    meters = {k: load_json(p / "METER-FINAL.json") for k, p in paths.items()}
    meters["paused"] = load_json(resumed / "METER-PAUSE.json")
    return {"scope": "SYNTHETIC_ONLY", "lock_status": "LOCK_PENDING",
            "paired_science_file_count": len(receipts["fresh"]["files"]),
            "same_checkpoint_and_science_hashes": True, "same_historical_factorial_track2_scores": True,
            "intent": intent, "decision": decisions["fresh"], "terminal_meter_anchors": terminal,
            "meters": meters, "means": means, "worlds": phase_metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("resumed", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.fresh, args.resumed), indent=2, allow_nan=False))
