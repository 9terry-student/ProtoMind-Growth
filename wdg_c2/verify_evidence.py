"""Validate exported raw archives and compare predictions across independent runs."""
import gzip
import json
from collections import Counter
from pathlib import Path

from wdg01a.common import digest


HERE = Path(__file__).resolve().parent / "evidence"


def read(name):
    raw = (HERE / name).read_bytes()
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def science(row):
    results, predictions, previous = [], [], "0"*64
    expect = "LOCK"
    for number, event in enumerate(row["journal"], 1):
        body = {k: v for k, v in event.items() if k not in {"seq", "sha"}}
        if (event["seq"], event["kind"], event["sha"]) != (
                number, expect, digest([number, previous, body])):
            raise ValueError("journal sequence or digest mismatch")
        previous = event["sha"]
        payload = event["payload"]
        if expect == "LOCK":
            lock = payload["lock"]
            lock_sha = digest(lock)
            if lock_sha != payload["lock_sha256"]:
                raise ValueError("altered prediction lock")
            predictions.append(lock["prediction"])
            expect = "STARTED"
        elif expect == "STARTED":
            if payload["lock_sha256"] != lock_sha:
                raise ValueError("wrong start binding")
            attempt = payload["attempt"]
            expect = "RESULT"
        else:
            result = payload["receipt"]["result"]
            bindings = (result["lock_sha256"], result["attempt"], result["world_seal"],
                        result["evaluator_sha256"], digest(result))
            if bindings != (lock_sha, attempt, lock["prediction"]["world_seal"],
                            lock["prediction"]["evaluator_sha256"], payload["result_sha256"]):
                raise ValueError("receipt bindings mismatch")
            if result["evaluated_at"] < lock["fixed_at"]:
                raise ValueError("evaluation precedes seal")
            results.append(result["outcome"])
            expect = "LOCK"
    if expect != "LOCK" or not row["rejection_probes"]["bad_receipt_rejected"]:
        raise ValueError("incomplete or unauthenticated evaluation")
    return {"predictions": predictions, "outcomes": results, "trace": row["trace"]}


def summary():
    a, b = [read("physics_"+part+".json") for part in ("primary", "replay")]
    if a["roots"] != b["roots"] or digest(a["roots"]) != a["science_sha256"] or a["science_sha256"] != b["science_sha256"]:
        raise ValueError("physics replay mismatch")
    statuses = Counter((k, result["status"]) for root in a["roots"] for k, result in root["goals"].items())
    summary = {"physics": a["summary"], "physics_sha256": a["science_sha256"],
               "physics_primary_cpu_seconds": a["cpu_seconds"],
               "physics_replay_cpu_seconds": b["cpu_seconds"],
               "goal_status_counts": {" ".join(k): v for k, v in sorted(statuses.items())},
               "successors": {}}
    for track in ("p18", "tb"):
        a, b = [read(f"{track}_{part}.json.gz") for part in ("primary", "replay")]
        x, y = science(a), science(b)
        if x != y or not (a["status"] == b["status"] == "SUCCESSOR_CORE_ADAPTER_VERIFIED"):
            raise ValueError(track+" successor smoke replay mismatch")
        metric = {k: v for k, v in a["result"].items() if k != "restore"}
        summary["successors"][track] = {
            "count_seals": len(x["predictions"]), "science_sha256": digest(x),
            "checkpoint_equal_next_call": a["result"]["restore"]["deterministic_restore"],
            "actions_and_observations": metric,
            "primary_cost": a["learner_cost"], "replay_cost": b["learner_cost"],
            "primary_host_cpu_seconds": a["evaluator_coordinator_cpu_seconds"],
            "replay_host_cpu_seconds": b["evaluator_coordinator_cpu_seconds"],
        }
    return summary


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
