"""Verify every prospective receipt, then compute paired development contrasts."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .wire import digest, file_hash, lock


def read(path):
    return json.loads(path.read_bytes())


def rho(x, y):
    def ranks(v):
        _, groups, counts = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts + 1) / 2)[groups]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def verify(path, protocol, hashes):
    init = read(path / "initial.json")
    committed = read(path / "prediction.lock.json")
    result = read(path / "result.json")
    assert result["lock_sha256"] == file_hash(path / "prediction.lock.json")
    assert committed["initial"] == file_hash(path / "initial.json")
    assert committed["checkpoint_sha256"] == file_hash(path / "model.pt")
    assert committed["route_lock"] == file_hash(path / "route.lock.json")
    assert committed["code_hashes"] == hashes
    trace, scores, components, noise_proxies = [], [], [], []
    rows = init["rows"].copy()
    for step, receipt in enumerate(committed["responses"]):
        qpath = path / f"q{step:02d}.lock.json"
        rpath = path / f"q{step:02d}.response.json"
        q = read(qpath)
        r = read(rpath)
        assert receipt == file_hash(rpath)
        assert r["query_sha256"] == file_hash(qpath)
        assert q["prior_trace"] == digest(trace)
        assert q["prior_observations"] == digest(rows)
        i, a = q["selected"]
        assert r["row"] == [q["menu"]["observations"][i], a, r["y"]]
        trace.append([step, i, a])
        rows.append(r["row"])
        scores.append(q["selected_score"])
        effect = q["components"].get("predicted_variance_reduction")
        components.append(None if effect is None else effect[i][a])
        noise = q["components"].get("variance")
        noise_proxies.append(None if noise is None else noise[i][a])
    assert digest(trace) == committed["trace_sha256"]
    assert digest(rows) == committed["history_sha256"] == result["history_sha256"]
    case = result["case"]
    cfg = protocol["accounting"]
    accounted = result["account"]
    assert len(trace) == accounted["query_samples"]
    unit = 0
    for step, _, _ in trace:
        unit += cfg["candidates"] + 2 * (1 + step % 3) + 1 if case["mode"] == "paid" else 1
    assert accounted["charged_units"] == unit
    assert unit + accounted["unused_budget"] == cfg["budget"]
    assert accounted["sensor_reads"] == len(trace) * cfg["candidates"]
    lock_pred = np.asarray(committed["predictions"]["selected"])
    truth = np.asarray(result["holdout_truth"])
    assert np.isclose(np.mean((lock_pred - truth) ** 2), result["metrics"]["selected"]["mse"], atol=1e-14)
    reached = np.asarray(result["goals"]["selected"]["reachable_by_mean"])
    successes = np.asarray(result["goals"]["selected"]["success"])
    rewards = np.asarray(result["goals"]["selected"]["outcomes"])
    np.testing.assert_array_equal(successes, rewards.sum(axis=1) >= committed["threshold"])
    assert len(successes) == cfg["goal_count"]
    cut = case["arm"] == "NO_DEPENDENCY"
    label = committed["final_routed_label"]
    # Fix the end-of-episode route for the whole curve. Route switching would
    # otherwise contaminate the change attributed to a single observation.
    curve = [v[label] for v in result["learning_curve"]]
    clean_gain = [b["clean_mse"] - n["clean_mse"] for b, n in zip(curve, curve[1:])]
    high_gain = [b["high_mse"] - n["high_mse"] for b, n in zip(curve, curve[1:])] if curve[0]["high_mse"] is not None else []
    pure_cf = [{k: v[label][k] - curve[int(step) + 1][k]
                for k in ("clean_mse", "high_mse") if v[label][k] is not None}
               for step, v in result["continuation_without_sample"].items()]
    initial = result["metrics"]["initial_routed"]
    final = result["metrics"]["selected"]
    route_only = result["metrics"][committed["final_routed_label"]]["clean_mse"] - result["metrics"][result["initial_selected_label"]]["clean_mse"]
    row = {**case, **final, "goals_success": float(successes.mean()), "goals_reachable": int(reached.sum()),
           "goals_success_reachable": float(successes[reached].mean()) if reached.any() else None,
           "goal_mean_regret": result["goals"]["selected"]["mean_regret"],
           "selected_model": committed["routed_label"],
           "false_unification": (committed["routed_label"] == "shared") if case["family"] == "D" and label != "neural" else None,
           "shared_clean": result["metrics"].get("shared", {}).get("clean_mse"),
           "independent_clean": result["metrics"].get("independent", {}).get("clean_mse"),
           "route_only_clean_effect": route_only if not cut else None,
           "initial_clean": initial["clean_mse"], "clean_gain_from_initial": initial["clean_mse"] - final["clean_mse"],
           "query_high_count": sum(result["query_high"]), "query_high_fraction": mean(result["query_high"]),
           "query_discriminating": sum(result["query_discriminating"]),
           "truth_variance_high": result["truth_variance_high"], "noise_floor_high": result["noise_floor_high"],
           "selected_score_vs_clean_gain_rho": rho(scores, clean_gain) if scores[0] is not None else None,
           "selected_score_vs_high_gain_rho": rho(scores, high_gain) if scores[0] is not None and high_gain else None,
           "variance_reduction_vs_clean_gain_rho": rho(components, clean_gain) if components[0] is not None else None,
           "variance_reduction_vs_high_gain_rho": rho(components, high_gain) if components[0] is not None and high_gain else None,
           "no_new_sample_cf_clean_gain": mean(c["clean_mse"] for c in pure_cf) if pure_cf else None,
           "no_new_sample_cf_high_gain": mean(c["high_mse"] for c in pure_cf) if pure_cf and high_gain else None,
           "all_step_clean_gain": mean(clean_gain), "all_step_high_gain": mean(high_gain) if high_gain else None,
           "noise_estimate_at_chosen_high": mean(n for n,h in zip(noise_proxies,result["query_high"]) if h) if noise_proxies[0] is not None and any(result["query_high"]) else None,
           "noise_estimate_at_chosen_clean": mean(n for n,h in zip(noise_proxies,result["query_high"]) if not h) if noise_proxies[0] is not None and not all(result["query_high"]) else None}
    row.update({k: v for k, v in result["cost"].items() if isinstance(v, (float, int))})
    row.update({f"cpu_{k}": v for k, v in result["cost"]["cpu_stage_seconds"].items()})
    row["fit_plus_inquiry_cpu"] = row["cpu_fit"] + row["cpu_inquiry"]
    row["rss_mib"] = row["rss_sampled_bytes"] / 2**20
    return row, trace, digest(rows), committed


def stats(v):
    return {"n_roots": len(v), "mean": mean(v), "sd": stdev(v) if len(v) > 1 else None,
            "min": min(v), "max": max(v), "positive": sum(x > 0 for x in v),
            "negative": sum(x < 0 for x in v), "ties": sum(x == 0 for x in v)}


def summarize(rows):
    return {k: mean(v) for k in rows[0] if k not in ("seed", "learner_seed")
            and (v := [r[k] for r in rows if isinstance(r.get(k), (int, float))])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    done = read(a.run / "COMPLETED.json")
    run = read(a.run / "RUN.json")
    p = run["protocol"]
    assert not done["failures"]
    n = sum(map(len, p["roots"].values())) * (len(p["arms"]) * len(p["variants"]) + len(p["ideal_arms"]))
    assert len(done["episodes"]) == n == len(set(done["episodes"]))
    paired, groups = defaultdict(dict), defaultdict(list)
    rows = []
    for name in done["episodes"]:
        row, trace, history, commit = verify(a.run / name, p, run["file_sha256"])
        key = (row["family"], row["seed"], row["mode"], row["variant"])
        paired[key][row["arm"]] = (row, trace, history, commit)
        groups[key[0], key[2], key[3], row["arm"]].append(row)
        rows.append(row)
    for (family,seed,mode,variant), values in paired.items():
        if mode != "paid":
            continue
        core, trace, hist, commit = values["VOI_COMBINED"]
        for arm in ("NO_DEPENDENCY", "REP_SIGN"):
            assert values[arm][1:3] == (trace, hist)
        assert values["REP_SIGN"][3]["predictions"] == commit["predictions"]
        assert values["QUESTION_REPLACE"][1:3] == values["RANDOM"][1:3] == values["NEURAL_RANDOM"][1:3]
        assert values["QUESTION_REPLACE"][3]["predictions"] == values["RANDOM"][3]["predictions"]
        if variant == "native":
            for arm, val in paired[family,seed,"ideal","native"].items():
                assert values[arm][1] == val[1][:len(values[arm][1])]
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "WORLD_METRICS.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:(r["family"],r["mode"],r["variant"],r["seed"],r["arm"])))
    factors, contrasts, costs = {}, {}, {}
    endpoints = ("clean_mse", "high_mse", "mse", "goals_success", "query_high_fraction",
                 "query_discriminating", "fit_plus_inquiry_cpu", "goal_mean_regret")
    for f, seeds in p["roots"].items():
        factors[f], contrasts[f], costs[f] = {}, {}, {}
        def obtain(seed, mode, variants, arm, field):
            v = [paired[f,seed,mode,k][arm][0][field] for k in variants]
            return mean(v) if all(x is not None for x in v) else None
        for endpoint in endpoints:
            paid = [tuple(obtain(s, "paid", p["variants"], arm, endpoint)
                          for arm in ("BASE","NOISE_ONLY","EPISTEMIC_ONLY","VOI_COMBINED")) for s in seeds]
            if paid[0][0] is None:
                continue
            factors[f][endpoint] = {
                "noise": stats([((b-a)+(d-c))/2 for a,b,c,d in paid]),
                "epistemic": stats([((c-a)+(d-b))/2 for a,b,c,d in paid]),
                "interaction": stats([d-b-c+a for a,b,c,d in paid])}
            contrasts[f][endpoint] = {arm: stats([row[3]-obtain(s,"paid",p["variants"],arm,endpoint)
                for s,row in zip(seeds,paid)]) for arm in p["arms"] if arm != "VOI_COMBINED"}
            costs[f][endpoint] = stats([
                (obtain(s,"paid",["native"],"VOI_COMBINED",endpoint)-obtain(s,"paid",["native"],"NOISE_ONLY",endpoint)) -
                (obtain(s,"ideal",["native"],"VOI_COMBINED",endpoint)-obtain(s,"ideal",["native"],"NOISE_ONLY",endpoint))
                for s in seeds])
    lock(a.output / "ANALYSIS.json", {"verified_episodes": len(rows), "independent_roots": sum(map(len,p["roots"].values())),
        "means": {"|".join(g):summarize(v) for g,v in groups.items()},
        "paid_root_average_factorial": factors, "paid_root_average_combined_minus_other": contrasts,
        "cost_interaction_paid_minus_ideal_combined_minus_noise_native":costs,
        "same_history_checks":"passed", "status":"DEVELOPMENT_ONLY / SCIENTIFIC_HOLD",
        "counts": {"tuning_worlds": len(p["tuning_roots"]), "independent_confirmation": 0}})


if __name__ == "__main__":
    main()
