"""Locked paired root statistics, bootstrap-free DEV readback and cost curves."""
import argparse
import csv
import json
from pathlib import Path

from runner import HERE, CONTRACT, canon, date, digest, hash_bytes, put, read, semantic
import numpy as np
from scipy.stats import t


def target(raw, worlds, arm, stage, case):
    return np.mean([raw["dynamics"][w]["arms"][arm]["risk"][str(stage)][case]["risk"] for w in worlds])


def stats(raw):
    d, f = raw["dynamics"], raw["formation"]
    meaningful = ("related", "partial")

    def m(arms, stage=12, case="unseen", worlds=meaningful):
        if isinstance(arms, str):
            return target(raw, worlds, arms, stage, case)
        return [target(raw, worlds, arm, stage, case) for arm in arms]

    def birth(arm, worlds, metric="accepted"):
        return np.mean([r[metric] if metric == "accepted" else r["risk"]["unseen"]["risk"]
                        for world in worlds for r in f[world]["arms"][arm][1:]])

    def common(arm, worlds=("shared", "partial")):
        return np.mean([f[world]["common"]["arms"][arm]["risk"]["unseen"]["risk"] for world in worlds])

    fx = m("functional")
    direct = ("kernel_direct", "multitask", "flat_replay")
    novelty = ("shared", "partial")
    return [
        m("kernel_direct") - fx, m("multitask") - fx,
        m("flat_replay", 36, "unseen", ("unrelated",)) - m("functional", 36, "unseen", ("unrelated",)),
        m("raw_rollout", 12, "long") - m("predictive_state", 12, "long"),
        m("shared_cov", 12, "long") - m("predictive_state", 12, "long"),
        m("blocked") - fx, m("unrelated_call") - fx, m("random_call") - fx,
        m("blocked") - m("restored"),
        [v - m("functional", 0) for v in m(direct, 0)],
        [v - m("functional", 12, "long") for v in m(direct, 12, "long")],
        m("functional", 0, "seen") - m("functional", 84, "seen"),
        birth("counter", novelty) - birth("counter", ("static", "alias")),
        birth("retain", novelty, "risk") - birth("counter", novelty, "risk"),
        birth("permuted", novelty, "risk") - birth("counter", novelty, "risk"),
        birth("unconditional", novelty, "risk") - birth("counter", novelty, "risk"),
        birth("flat", novelty, "risk") - birth("counter", novelty, "risk"),
        common("pooled") - common("formed_common"),
        [common(a) - common("formed_common") for a in ("covariance", "joint_svd")],
        float(f["shared"]["common"]["integrated"]) - float(f["none"]["common"]["integrated"]),
    ]


def records(path):
    prov = json.loads((path / "PROVENANCE.json").read_bytes())
    complete = json.loads((path / "COMPLETE.json").read_bytes())
    assert complete["root_count"] == len(prov["roots"])
    answer = []
    for root in prov["roots"]:
        file = path / f"root-{root}.json.gz"
        data = read(file)
        evidence = complete["witnesses"][str(root)]
        assert data["root"] == root and digest(file) == evidence["raw"]
        assert hash_bytes(canon(semantic(data))) == evidence["semantic"]
        answer.append(data)
    return prov, answer


def calibration(path, output):
    assert path.name.startswith("afiCal")
    prov, data = records(path)
    assert prov["stage"] == "cal"
    blind = [world["scale"] for root in data for world in root["dynamics"].values()]
    test_energy = [float(np.mean(np.asarray(world["test"]["unseen"][2]) ** 2) / world["scale"])
                   for root in data for world in root["dynamics"].values()]
    put(output, {"id": "afiCalibrationLock001", "timestamp_kst": date(), "scale_median": float(np.median(blind)),
                 "raw_unseen_energy_median": float(np.median(test_energy)), "observational_range": [min(blind), max(blind)],
                 "conditions": "Treatment-blind raw signal and mechanical restore verified. N64 targets .482 paired SD (approx 80% power, 25 tests). Floors and source retained.",
                 "count": len(data), "freeze": prov["freeze"], "calibration_manifest": digest(path / "COMPLETE.json")})


def intervals(sample, total, n):
    matrix = np.asarray(sample, dtype=float).reshape(n, -1)
    est = matrix.mean(axis=0)
    std = matrix.std(axis=0, ddof=1)
    stderr = std / np.sqrt(n)
    half = t.ppf(1 - .05 / (2 * total), n-1) * stderr
    ordinary = t.ppf(.975, n-1) * stderr
    return {"effect": float(est.min()), "simultaneous": [float(v.min()) for v in (est-half, est+half)],
            "ordinary": [float(v.min()) for v in (est-ordinary, est+ordinary)],
            "paired_sd_max": float(std.max()), "components": est.tolist()}


def analysis(path, output):
    prov, data = records(path)
    spec = json.loads(CONTRACT.read_bytes())
    paired = [stats(root) for root in data]
    number = sum(np.asarray(cell).size for cell in paired[0])
    tests = []
    for j, (label, h, floor) in enumerate(spec["endpoints"]):
        r = intervals([row[j] for row in paired], number, len(data))
        low, high = r["simultaneous"]
        status = "support" if low > floor else "failed_magnitude" if high < floor else "inconclusive"
        tests.append({"label": label, "hypothesis": "H41-" + h, "floor": floor,
                      "status": status if prov["stage"] == "rep" else "descriptive", **r})
    dynamics, birth = {}, {}
    for world, w in data[0]["dynamics"].items():
        dynamics[world] = {}
        for name in w["arms"]:
            arms = [r["dynamics"][world]["arms"][name] for r in data]
            aggregates = {k: float(np.mean([a[k] for a in arms])) for k in
                          ("source_cpu", "target_cpu", "evaluator_cpu", "active_bytes", "call_count")}
            aggregates["risk"] = {n: {case: float(np.mean([a["risk"][n][case]["risk"] for a in arms]))
                                      for case in w["test"]} for n in ("0", "12", "36", "84")}
            aggregates["cpu_curve"] = {n: float(np.mean([a["risk"][n]["learning_cpu_cumulative"] for a in arms]))
                                      for n in ("0", "12", "36", "84")}
            dynamics[world][name] = aggregates
    for world, w in data[0]["formation"].items():
        birth[world] = {}
        for name in w["arms"]:
            samples = [p for r in data for p in r["formation"][world]["arms"][name][1:]]
            birth[world][name] = {k: float(np.mean([s[k] for s in samples])) for k in
                                  ("accepted", "trigger", "cpu", "active_bytes", "validation_gain")}
            birth[world][name]["unseen"] = float(np.mean([s["risk"]["unseen"]["risk"] for s in samples]))
        cs = [r["formation"][world]["common"] for r in data]
        birth[world]["common"] = {"integrated": float(np.mean([v["integrated"] for v in cs])),
                                  "risk": {name: float(np.mean([v["arms"][name]["risk"]["unseen"]["risk"] for v in cs]))
                                           for name in cs[0]["arms"]}}
    put(output, {"id": prov["id"], "stage": prov["stage"], "n": len(data), "family": number, "endpoints": tests,
                 "dynamics": dynamics, "formation": birth, "source_complete_sha256": digest(path / "COMPLETE.json")})
    with output.with_suffix(".csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["root", "endpoint", "component", "effect"])
        for raw, cells in zip(data, paired):
            for (label, _, _), cell in zip(spec["endpoints"], cells):
                for i, value in enumerate(np.atleast_1d(cell)):
                    writer.writerow([raw["root"], label, i, value])
    with output.with_name(output.stem + "-curves.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["world", "arm", "target_steps", "total_steps", "mean_unseen_mse",
                         "target_core_ns", "total_core_ns", "active_bytes"])
        for world, arms in dynamics.items():
            for arm, entry in arms.items():
                for n, value in entry["risk"].items():
                    target_cpu = entry["cpu_curve"][n]
                    writer.writerow([world, arm, int(n), 480 + int(n), value["unseen"], target_cpu,
                                     target_cpu + entry["source_cpu"], entry["active_bytes"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--lock", action="store_true")
    args = p.parse_args()
    if args.lock:
        calibration(args.run, args.output)
    else:
        analysis(args.run, args.output)


if __name__ == "__main__":
    main()
