"""Conditional DEV test of reuse with cumulative source and target costs."""
import argparse
import csv
import json
from pathlib import Path
from time import process_time_ns

from runner import canon, digest, kst, write_json_new
import numpy as np
from scipy.stats import t

from core import Interface, Learner
from dynamic import ACTIONS, PAIRS, DynamicWorld, representation
from novel import effect, trial

HERE = Path(__file__).parent
ARM = ("direct", "fixed_knowledge", "source_direct", "source_matched_multitask",
       "replay", "reuse", "always_reuse", "remove_knowledge", "remove_inquiry")


def outcome(root, kind):
    world = DynamicWorld.make(root, "delayed")
    rng = np.random.default_rng(np.random.SeedSequence([root, kind == "related", 406]))
    birth = trial(root, "shared_error")
    discovery = birth["features"]["counterexample"]
    birth_rows = birth["rows"]
    birth_index = np.array([row["pair"] for row in birth_rows])
    birth_y = np.array([row["y"] for row in birth_rows])
    # Independently drawn target law sharing only geometry and, in the related arm,
    # the nominal residual structure. It is available to the environment alone.
    ancestral = world.source[:, ACTIONS:].mean(axis=2)
    base = ancestral.mean(axis=0) + rng.normal(0, .4, len(ancestral)) @ (ancestral - ancestral.mean(axis=0)) / 4
    true = base + effect(world, rng, "shared_error" if kind == "related" else "independent_error")
    world.base[ACTIONS:] = true
    world.noise[:24, ACTIONS:] = rng.normal(0, .17, (24, PAIRS))
    defaults = rng.choice(PAIRS, 24, p=world.demand)
    menu = np.bincount(world.requests, minlength=PAIRS) / len(world.requests)
    models = {}
    for arm in ARM:
        start = process_time_ns()
        n_source = world.source.size + len(world.requests) if arm != "direct" else len(world.requests)
        n_birth = 0
        birth_cpu = 0
        rank = representation(world, "learned")[ACTIONS:] if arm != "direct" else np.eye(PAIRS)
        baseline = representation(world, "source_direct")[ACTIONS:] if arm != "direct" else rank
        if arm in ("reuse", "always_reuse", "remove_inquiry"):
            n_birth = 2 * len(birth_rows)
            birth_cpu = birth["source_cpu"] + birth["generation_cpu"] + birth["arms"]["counterexample"]["cpu"]
            active = birth["accepted"] or arm == "always_reuse"
            if active:
                rank = np.c_[rank, np.asarray(discovery) * 1.6]
        if arm in ("source_direct", "source_matched_multitask", "replay"):
            rank = baseline
        if arm in ("source_matched_multitask", "replay", "remove_knowledge"):
            n_birth = 2 * len(birth_rows)
        if arm == "source_matched_multitask":
            # Source-matched empirical covariance with a regularized birth task map.
            from dynamic import fit
            birth_estimate = baseline @ fit(baseline, birth_index, birth_y, ridge=.18)
            rank = np.c_[baseline, birth_estimate]
        ip = Interface(rank, np.full(PAIRS, .17 ** 2), np.full(PAIRS, .002), menu)
        model = Learner(ip, [])
        if arm == "replay":
            for a, y in zip(birth_index, birth_y):
                model.observe(int(a), float(y))
        source_cpu = process_time_ns() - start + birth_cpu
        cpu, env_cpu, evaluation_cpu = 0, 0, 0
        trajectory, rows = [], []
        for k in range(24):
            start = process_time_ns()
            a = int(defaults[k]) if k < 4 or arm == "remove_inquiry" else int(np.argmax(model.scores("info")))
            cpu += process_time_ns() - start
            start = process_time_ns()
            first, second = divmod(a, ACTIONS)
            first_values = []
            def execute_second(first_y):
                first_values.append(first_y)
                return second
            _, y = world.interact(k, first, execute_second)
            env_cpu += process_time_ns() - start
            start = process_time_ns()
            model.observe(a, y)
            cpu += process_time_ns() - start
            start = process_time_ns()
            risk = float(np.sum(world.demand * (rank @ model.mean[0] - true) ** 2))
            evaluation_cpu += process_time_ns() - start
            # Both actions were executed to obtain every terminal observation.
            rows.append([first, second, first_values[0], y])
            trajectory.append([2 * (k + 1), risk, cpu + source_cpu])
        crossings = [k for k in range(2, len(trajectory)) if max(v[1] for v in trajectory[k-2:k+1]) <= .035]
        hit = crossings[0] if crossings else None
        models[arm] = {"risk": risk, "source_obs": n_source, "birth_obs": n_birth, "target_obs": 48,
                       "crossed": hit is not None, "n_to_goal": n_source + n_birth + (50 if hit is None else trajectory[hit][0]),
                       "core_to_goal_ns": source_cpu + cpu if hit is None else trajectory[hit][2],
                       "cpu": cpu, "source_cpu": source_cpu, "eval_cpu": evaluation_cpu, "env_cpu": env_cpu,
                       "trajectory": trajectory, "rows": rows}
    return {"arms": models, "accepted_birth": birth["accepted"], "birth": birth}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("main_result", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    evidence = json.loads(args.main_result.read_text(encoding="utf8"))
    assert evidence["stage"] == "rep"
    criteria = {row["id"]: row["decision"] for row in evidence["endpoints"]}
    assert criteria[12] == "support" or all(criteria[i] == "support" for i in (15, 16))
    contract = HERE / "REUSE_DEV_CONTRACT.json"
    lo, hi = json.loads(contract.read_text(encoding="utf8"))["roots"]
    args.output.mkdir(parents=True)
    data = []
    code = ["runner.py", "core.py", "reuse.py", "novel.py", "dynamic.py", "REUSE_DEV_CONTRACT.json"]
    write_json_new(args.output / "PROVENANCE.json", {"id": "dkiReuse001", "root_range": [lo, hi],
                   "started": kst(), "main_RESULT_SHA256": digest(args.main_result),
                   "code": {n: digest(HERE / n) for n in code}})
    for root in range(lo, hi + 1):
        try:
            entry = {kind: outcome(root, kind) for kind in ("related", "unrelated")}
            path = args.output / f"root-{root}.json"
            write_json_new(path, entry)
            data.append((root, entry, digest(path)))
        except BaseException:
            import traceback
            (args.output / f"FAILURE-{root}.txt").write_text(traceback.format_exc(), encoding="utf8")
            raise
    cells = {}
    n = len(data)
    for kind in ("related", "unrelated"):
        cells[kind] = {arm: {} for arm in ARM}
        for arm in ARM:
            for metric in ("risk", "crossed", "n_to_goal", "core_to_goal_ns", "source_obs", "birth_obs", "target_obs"):
                cells[kind][arm][metric] = float(np.mean([r[kind]["arms"][arm][metric] for _, r, _ in data]))
    contrasts = {}
    for arm in ("direct", "source_direct"):
        contrasts[arm] = {}
        for metric in ("risk", "n_to_goal", "core_to_goal_ns"):
            vals = np.array([r["related"]["arms"][arm][metric] - r["related"]["arms"]["reuse"][metric] for _, r, _ in data])
            error = t.ppf(.975, n - 1) * vals.std(ddof=1) / np.sqrt(n)
            contrasts[arm][metric] = [float(vals.mean()), float(vals.mean() - error), float(vals.mean() + error)]
    write_json_new(args.output / "COMPLETE.json", {"id": "dkiReuse001", "n": n, "finished": kst(),
                   "witness": {root: h for root, _, h in data}, "means": cells, "paired": contrasts})
    with (args.output / "CURVES.csv").open("x", newline="", encoding="utf8") as f:
        rows = csv.writer(f)
        rows.writerow(["world", "arm", "target_observations", "mean_risk", "mean_total_cpu_ns"])
        for kind in ("related", "unrelated"):
            for arm in ARM:
                for row in np.mean([r[kind]["arms"][arm]["trajectory"] for _, r, _ in data], axis=0):
                    rows.writerow([kind, arm, *row])


if __name__ == "__main__":
    main()
