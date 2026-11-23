"""Verify development evidence and summarize comparisons by independent world."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from p18_open_concept_h002.core import sha
from .study import byte_hash, persist


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(run, entry):
    directory = run / "{family}-{seed}-{arm}".format(**entry)
    lock_path = directory / "prediction_lock.json"
    result = read(directory / "result.json")
    lock = read(lock_path)
    initial = read(directory / "initial.json")
    assert entry == result["result"]
    for path, key in ((lock_path, "prediction_lock_sha256"),
                      (directory / "model.pt", "model_sha256"),
                      (directory / "initial.json", "initial_sha256"),
                      (directory / "validation_lock.json", "validation_sha256"),
                      (directory / "questions.jsonl", "queries_sha256")):
        expected = entry[key] if key == "prediction_lock_sha256" else lock[key]
        assert byte_hash(path) == expected
    rows = initial["rows"].copy()
    pairing = []
    pending = None
    with (directory / "questions.jsonl").open(encoding="utf-8") as log:
        for line in log:
            item = json.loads(line)
            if item["type"] == "before_action":
                assert pending is None
                record = item["record"]
                assert item["sha256"] == sha(record)
                assert record["prior_observations_sha256"] == sha(rows)
                if record["decision"] not in {"REMOVED", "DEFERRED"}:
                    pending = item
                continue
            assert pending is not None
            assert item["type"] == "response" and item["question_sha256"] == pending["sha256"]
            rec = pending["record"]
            row = item["row"]
            assert (row["x"], row["action"]) == (rec["x"], rec["action"])
            rows.append(row)
            if len(rec["rival_predictions"]) == 2:
                first, second = rec["rival_predictions"]
                pairing.append((first - row["y"]) ** 2 - (second - row["y"]) ** 2)
            pending = None
    assert pending is None and sha(rows) == lock["training_sha256"]
    assert len(rows) == entry["cost"]["initial_actions"] + entry["cost"]["inquiry_actions"]
    truth = np.asarray(result["holdout_truth"])
    actual = np.asarray(lock["test_predictions"][lock["selected"]])
    assert np.isclose(((truth - actual) ** 2).mean(), entry["selected"]["mse"], atol=1e-13)
    return lock, pairing, result["holdout_truth"]


def flat(entry, diffs):
    cost = entry["cost"]
    latent = entry["representation_interventions"]
    return {"family": entry["family"], "seed": entry["seed"], "arm": entry["arm"],
            "mse": entry["selected"]["mse"], "clean_mse": entry["selected"]["clean_mse"],
            "trap_mse": entry["selected"]["trap_mse"], "theory": entry["theory"],
            "false_unification": entry["false_unification"], "trap_questions": entry["trap_questions"],
            "distinguishing_questions": entry["distinguishing_questions"],
            "deferred": entry["deferred"], "removed": entry["removed"],
            "rival_realized_shared_minus_independent_sqerr": mean(diffs) if diffs else None,
            "selected_action0_mse": entry["selected"]["action_mse"][0],
            "selected_action1_mse": entry["selected"]["action_mse"][1],
            "rank_accuracy": entry["selected"]["rank_accuracy"],
            "zero_latent_shared_mse": latent["shared_zero_latent"]["mse"] if latent else None,
            "permuted_latent_shared_mse": latent["shared_permuted_latent"]["mse"] if latent else None,
            "shared_mse": entry["rival_metrics"][0]["mse"] if latent else None,
            "independent_mse": entry["rival_metrics"][1]["mse"] if latent else None,
            "inquiry_actions": cost["inquiry_actions"], "validation_actions": cost["validation_actions"],
            "initial_actions": cost["initial_actions"], "candidate_contexts": cost["candidate_contexts"],
            "gradient_steps": cost["gradient_steps"], "training_sample_steps": cost["training_sample_steps"],
            "scoring_feature_rows": cost["scoring_feature_rows"], "model_context_pairs": cost["prediction_context_model_pairs"],
            "sampled_rss_mib": cost["sampled_rss_max_bytes"] / 2**20, "parameters": sum(cost["parameters"]),
            "tensor_parameter_bytes": cost["tensor_parameter_bytes"], "process_cpu_seconds": cost["process_cpu_seconds"],
            "cpu_fit": cost["cpu_seconds"]["fit"], "cpu_inquiry": cost["cpu_seconds"]["inquiry"],
            "wall_seconds": cost["wall_seconds"]}


def summarize(rows):
    ignore = {"family", "seed", "arm", "theory"}
    fields = [k for k in rows[0] if k not in ignore]
    return {k: mean([r[k] for r in rows if r[k] is not None])
            for k in fields if any(r[k] is not None for r in rows)}


def historical(path):
    record = read(path)
    measures = []
    for seed in range(1, 5):
        runs = [v for v in record["interventions"] if v["seed"] == seed]
        base = runs[0]
        replacements = [v for v in runs if v["replace_draw"]]
        measures.append({"seed": seed, "archived": base["archived_mse"], "replay": base["selected_mse"],
                         "replacement_mean_mse": mean(v["selected_mse"] for v in replacements),
                         "replacement_improved_n": sum(v["selected_mse"] < base["selected_mse"] for v in replacements),
                         "active_probe_edge": base["abs_probe_max_coordinate_mean"],
                         "replacement_probe_edge": mean(v["abs_probe_max_coordinate_mean"] for v in replacements),
                         "active_holdout_to_train_distance": mean(base["nearest_train_by_action"]),
                         "replacement_holdout_to_train_distance": mean(mean(v["nearest_train_by_action"]) for v in replacements),
                         "longer_fit_mse": runs[1]["selected_mse"],
                         "shifted_init_mse": [v["selected_mse"] for v in runs if v["initialization_shift"]],
                         "replay_route": base["route"],
                         "replacement_integrate_n": sum(v["route"] == 0 for v in replacements)})
    return {"verified_members": record["archive_members_verified"], "worlds": measures}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("h002", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    source = read(a.run / "summary.json")
    assert not source["failures"]
    config = read(a.run / "run.json")["protocol"]
    rows, paired, works = [], {}, {}
    assert len(source["results"]) == len(config["arms"]) * sum(map(len, config["seeds"].values()))
    for entry in source["results"]:
        lock, rival_errors, truth = verify(a.run, entry)
        row = flat(entry, rival_errors)
        key = (row["family"], row["seed"])
        pair = paired.setdefault(key, {})
        assert row["arm"] not in pair
        pair[row["arm"]] = row
        lineage = works.setdefault(key, {})
        lineage[row["arm"]] = lock["training_sha256"]
        assert lineage.setdefault("truth_sha256", sha(truth)) == sha(truth)
        rows.append(row)
    for pair in works.values():
        assert pair["VOI"] == pair["NO_DEPENDENCY"]
        assert pair["RANDOM"] == pair["QUESTION_REPLACE"]
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "WORLD_METRICS.csv").open("x", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["family"], row["seed"], row["arm"])))
    groups = {}
    contrasts = {}
    for family in config["seeds"]:
        groups[family] = {arm: summarize([r for r in rows if r["family"] == family and r["arm"] == arm])
                          for arm in config["arms"]}
        family_pairs = [v for (f, _), v in paired.items() if f == family]
        contrasts[family] = {}
        for arm in config["arms"]:
            if arm == "VOI":
                continue
            data = [{"seed": v[arm]["seed"], "mse_diff": v["VOI"]["mse"] - v[arm]["mse"],
                     "clean_diff": v["VOI"]["clean_mse"] - v[arm]["clean_mse"]}
                    for v in family_pairs]
            contrasts[family][arm] = {"paired": data, "mean_delta": mean(v["mse_diff"] for v in data),
                "clean_mean_delta": mean(v["clean_diff"] for v in data),
                "wins": sum(v["mse_diff"] < 0 for v in data), "n_worlds": len(data)}
    persist(a.out / "ANALYSIS.json", {"verified_episodes": len(rows), "world_count": len(paired),
            "development_group_means": groups, "contrasts_voi_minus_control": contrasts,
            "h002_forensics": historical(a.h002), "confirmation": "SCIENTIFIC_HOLD"})


if __name__ == "__main__":
    main()
