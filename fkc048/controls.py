"""Pre-lock controls on actual boundary and proof artifacts."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from fkc045 import verify as V
from fkc046 import verify as H
from fkc046.run import blob
from fkc047.run import load

from .assess import check_boundary, check_steps, partitions
from .run import ARMS, plan_for


def reject(result, label, message, callback):
    try:
        callback()
    except ValueError as exc:
        H.require(str(exc).startswith(message), f"{label} failed away from target: {exc}")
    else:
        raise ValueError(f"Accepted bad {label}")
    result[label] = "REJECTED"


def controls(folder, resumed, pilot_report):
    plan = plan_for("pilot")
    seed = plan["seeds"][0]
    p = folder / str(seed)
    r = resumed / str(seed)
    report = json.loads(pilot_report.read_bytes())
    verdict = {}
    record, prefix = (load(p / f"ERE{x}.json.gz") for x in ("", "-boundary"))
    period = str(plan["retirement_period"])
    swapped = deepcopy(record)
    early = swapped["frames"][period]["new_edges"]
    late = swapped["frames"][str(int(period) + 4)]["new_edges"]
    early[-1], late[-1] = late[-1], early[-1]
    partitions(swapped, int(period))
    reject(verdict, "wrong_epoch_preserved_counts", "divergent recorded prefix frames",
           lambda: check_boundary(swapped, prefix, plan))
    duplicated = deepcopy(record)
    duplicated["frames"][period]["new_edges"].append(early[0])
    reject(verdict, "duplicated_edge", "invalid first-seen edge partition",
           lambda: partitions(duplicated, int(period)))
    foreign = {**prefix, "variant": "COH18"}
    reject(verdict, "foreign_checkpoint", "boundary identity differs",
           lambda: check_boundary(record, foreign, plan))
    pair, witness, red, bal = proof_fixture(report, record, period)
    check_steps(pair, witness, red, bal)
    reject(verdict, "missing_retained_premise", "final-pool proof does not replay",
           lambda: check_steps(pair, witness, red[1:], bal))
    for arm in ARMS:
        a, b = (load(loc / f"{arm}.json.gz") for loc in (p, r))
        H.require(a["state_digest"] == b["state_digest"], f"restart changed state: {arm}")
        for field in ("frames", "calls", "audit"):
            H.require(strip_measurements(a[field]) == strip_measurements(b[field]),
                      f"restart changed {field}: {arm}")
        verdict[f"resume_{arm}"] = "IDENTICAL_OPERATIONAL_TRAJECTORY"
    return verdict


def strip_measurements(data):
    if isinstance(data, dict):
        return {k: strip_measurements(v) for k, v in data.items()
                if "wall" not in k and k not in {"timing", "observation_capture_cost"}}
    if isinstance(data, list):
        return [strip_measurements(x) for x in data]
    return data


def proof_fixture(report, record, period):
    active = [V.parse_key(k) for k in record["audit"][period]["cycle"]["active_out_keys"]]
    arm = next(a for a in report["arms"] if a["seed"] == record["seed"] and a["arm"] == "ERE")
    for target in arm["targets"].values():
        witness = target["retained_active_proof"]
        if witness["status"] != "ENTAILED_VERIFIED":
            continue
        refs = V.rule_keys_of(witness["left_steps"] + witness["right_steps"])
        red = {V.key(*p): p for p in active if V.size(p[0]) > V.size(p[1])}
        k = next((r for r in sorted(refs) if r in red), None)
        if k is None:
            continue
        first = red.pop(k)
        bal = [p for p in active if V.size(p[0]) == V.size(p[1])]
        pair = [target["event"]["orig_lhs"], target["event"]["orig_rhs"]]
        return pair, witness, [first, *red.values()], bal
    raise ValueError("No genuine reducing witness to corrupt")



def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("resumed", type=Path)
    ap.add_argument("report", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    outcome = controls(args.folder, args.resumed, args.report)
    assert outcome
    with args.out.open("xb") as f:
        f.write(blob(outcome) + b"\n")
    print(outcome)


if __name__ == "__main__":
    main()
