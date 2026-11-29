"""Registered root-level paired inference and descriptive readback."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from runner import CONTRACT, digest, read_root, semantic, canon

NEEDED = ("separate", "small")
UNNEEDED = ("equal", "alias")


def outcomes(raw):
    l, d, h, o = (raw[k] for k in ("linear", "dynamics", "novelty", "operations"))

    def lm(worlds, arm, metric):
        return np.mean([l[world]["arms"][arm][metric] for world in worlds])

    def gain(worlds, a, b, metric="risk"):
        return lm(worlds, b, metric) - lm(worlds, a, metric)

    def dm(worlds, arm):
        return np.mean([d[world]["arms"][arm]["risk"] for world in worlds])

    def hm(arm):
        return np.mean([h[world]["arms"][arm]["heldout"] for world in h])

    def om(arm, metric):
        return np.mean([o[world][arm][metric] for world in o])

    return [
        gain(NEEDED, "dki", "info"),
        gain(NEEDED, "dki", "info") - gain(("aligned", "info"), "dki", "info"),
        gain(NEEDED, "dki", "disagree"),
        gain(NEEDED, "dki", "info", "regret"),
        gain(("info",), "dki", "info"),
        gain(NEEDED, "dki_direct", "info_direct"),
        (gain(NEEDED, "dki", "unrelated") + gain(NEEDED, "dki", "random_knowledge")) / 2,
        gain(NEEDED, "restored", "blocked"),
        (lm(NEEDED, "selective", "asks") - lm(UNNEEDED, "selective", "asks")) / 4,
        gain(UNNEEDED, "selective", "dki", "spend"),
        gain(NEEDED, "selective", "dki"),
        (dm(d, "fixed_info") + dm(d, "random_info")) / 2 - dm(d, "learned_info"),
        dm(("delayed",), "learned_info") - dm(("delayed",), "learned_dki"),
        [dm(("delayed",), "learned_info") - dm(("delayed",), "learned_dki"),
         dm(("delayed",), "two_disagree") - dm(("delayed",), "learned_dki")],
        (hm("scrub") + hm("unconditional")) / 2 - hm("counterexample"),
        hm("ordinary_direct") - hm("counterexample"),
        om("variance", "n") - om("decision", "n"),
        om("decision", "met") - om("variance", "met"),
    ]


def interval(samples, critical):
    x = np.array(samples, dtype=float)
    mean = np.mean(x, axis=0)
    error = critical * np.std(x, axis=0, ddof=1) / np.sqrt(len(x))
    if x.ndim > 1:
        return [float(min(v)) for v in (mean, mean - error, mean + error)]
    return [float(v) for v in (mean, mean - error, mean + error)]


def descriptors(records, track, metrics):
    by_world = {}
    for world, entry in records[0][track].items():
        arms = entry.get("arms", entry)
        by_world[world] = {}
        for arm in arms:
            if not isinstance(arms[arm], dict):
                continue
            cells = [r[track][world].get("arms", r[track][world])[arm] for r in records]
            by_world[world][arm] = {m: float(np.mean([c[m] for c in cells])) for m in metrics if m in cells[0]}
            if "harm" in cells[0]:
                by_world[world][arm]["harm_gt_002"] = float(np.mean([c["harm"] > .002 for c in cells]))
    return by_world


def diagnostic(records):
    mechanisms = {}
    for world in records[0]["linear"]:
        cells = [r["linear"][world]["arms"] for r in records]
        dki_pass = np.array([c["passive"]["risk"] - c["dki"]["risk"] for c in cells])
        predicted = np.array([c["passive"]["estimated_risk"] - c["dki"]["estimated_risk"] for c in cells])
        corr = np.corrcoef(dki_pass, predicted)[0, 1] if np.std(predicted) > 0 and np.std(dki_pass) > 0 else 0.
        mechanisms[world] = {
            "predicted_mean": float(predicted.mean()), "gain_mean": float(dki_pass.mean()), "correlation": float(corr),
            "action_change": float(np.mean([sum(a["action"] != b["action"] for a, b in zip(c["dki"]["rows"][16:20], c["blocked"]["rows"][16:20])) / 4 for c in cells])),
            "parent_use_risk_gain_on_dki": float(np.mean([c["dki_yoked_direct"]["risk"] - c["dki"]["risk"] for c in cells])),
            "parent_use_risk_gain_on_info": float(np.mean([c["info_yoked_direct"]["risk"] - c["info"]["risk"] for c in cells])),
        }
    return mechanisms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("output already exists")
    contract = json.loads(CONTRACT.read_text(encoding="utf8"))
    run = json.loads((args.run / "COMPLETE.json").read_text(encoding="utf8"))
    paths = sorted(args.run.glob("root-*.json.gz"))
    assert len(paths) == run["root_count"]
    records = list(map(read_root, paths))
    import hashlib
    for record, path in zip(records, paths):
        reference = run["witness"][str(record["root"])]
        assert digest(path) == reference["raw_sha256"]
        assert hashlib.sha256(canon(semantic(record)).encode()).hexdigest() == reference["semantic_sha256"]
    n = len(records)
    paired = [outcomes(r) for r in records]
    # Endpoint 14's composite applies both comparisons. Use an additional
    # split within that interval allocation to protect the two contrasts.
    n_hyp = len(contract["endpoints"])
    tests = []
    for i, (name, threshold) in enumerate(contract["endpoints"]):
        critical = t.ppf(1 - .05 / ((4 if i == 13 else 2) * n_hyp), n - 1)
        samples = [row[i] for row in paired]
        mean, low, high = interval(samples, critical)
        _, lo95, hi95 = interval(samples, t.ppf(.975, n - 1))
        status = "support" if low > threshold else "failed_magnitude" if high < threshold else "inconclusive"
        tests.append(dict(id=i + 1, name=name, threshold=threshold, mean=mean, simultaneous=[low, high],
                          ordinary=[lo95, hi95], decision=status if records[0]["stage"] == "rep" else "descriptive"))
    output = {"n": n, "stage": records[0]["stage"], "run": run["id"], "endpoints": tests,
              "linear": descriptors(records, "linear", ("risk", "offgrid", "regret", "asks", "spend", "cpu", "source_cpu", "env_cpu", "eval_cpu")),
              "dynamics": descriptors(records, "dynamics", ("risk", "cpu", "source_cpu", "env_cpu", "eval_cpu", "source_observations_full")),
              "novelty": descriptors(records, "novelty", ("heldout", "cpu", "eval_cpu")),
              "operating": descriptors(records, "operations", ("risk", "n", "met", "cost", "cpu", "env_cpu", "eval_cpu")),
              "mechanisms": diagnostic(records),
              "novelty_gate": {name: {k: float(np.mean([r["novelty"][name][k] for r in records]))
                                      for k in ("trigger", "accepted", "sentinel", "validation_gain", "generation_cpu", "source_cpu")}
                               for name in records[0]["novelty"]},
              "monitor": {name: {arm: {key: float(np.mean([len(r["monitor"][name][arm][key]) for r in records]))
                                        for key in ("alarms", "true_boundaries")} for arm in ("raw", "normalized")}
                          for name in records[0]["monitor"]}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf8")
    with args.output.with_suffix(".csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["root", "endpoint", "effect", "component"])
        for record, row in zip(records, paired):
            for i, sample in enumerate(row, 1):
                for component, effect in enumerate(np.atleast_1d(sample), 1):
                    writer.writerow([record["root"], i, effect, component])
    with args.output.with_name(args.output.stem + "-curves.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["track", "world", "arm", "observations", "mean_mse", "mean_core_ns", "mean_ask_cost"])
        for track in ("linear", "dynamics"):
            for world, obj in records[0][track].items():
                for arm in obj["arms"]:
                    sequence = np.array([record[track][world]["arms"][arm]["curve"] for record in records])
                    for row in np.mean(sequence, axis=0):
                        writer.writerow([track, world, arm, int(row[0]), *row[1:]])


if __name__ == "__main__":
    main()
