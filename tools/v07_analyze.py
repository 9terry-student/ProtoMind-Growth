"""Post-hoc only: common-data prediction, routed exposure, and paired summaries.

This evaluator never feeds its common test episodes or regime labels to the agent.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v05.core import rows_for
from track_b_v05.environment import collect
from track_b_v06.experiment import load_v05_frozen_checkpoint
from track_b_v06.loop import load_v06_checkpoint
from track_b_v07.experiment import ROOT, SCENARIOS, aggregate
from track_b_v07.loop import ContinuousPlanningLoop


def analyze(folder):
    torch.set_num_threads(1)
    folder = Path(folder)
    results, details, cache = [], [], {}
    lock = json.loads((folder / "execution_lock.json").read_text(encoding="utf-8"))
    for file in sorted((folder / "runs").glob("*.json")):
        run = json.loads(file.read_text(encoding="utf-8"))
        if run["code_sha256"] != lock["code_sha256"]:
            raise ValueError("Mixed runtime fingerprints")
        idx, seed = run["seed_index"], run["eval_seed"]
        model, cells, edges, path, sha = load_v05_frozen_checkpoint(idx, ROOT / "evidence/formal")
        loop = ContinuousPlanningLoop(run["condition"], model, cells, edges, path, sha, seed,
                                    static_warmup_episodes=16, validate_every_episodes=4,
                                    probe_budget=lock["protocol"]["probe_budget"])
        state = load_v06_checkpoint(folder / "checkpoints" / (file.stem + ".pt"))
        if loop.monitor is not None:
            loop.monitor.load_state_dict(state["monitor"])
        loop.controller.load_state_dict(state["controller"])
        final_kind = SCENARIOS[run["scenario"]][-1][0]
        key = (idx, seed, final_kind)
        if key not in cache:
            episodes = tuple(collect(final_kind, seed + 90000, f"common/{seed}", 48))
            cache[key] = loop.base_predictor.samples(episodes)
        common = cache[key]
        predicted = loop.controller.predictor.predict(common.x, common.a, common.source)[0]
        common_mse = float(np.square(predicted - common.y).mean())
        samples = loop.base_predictor.samples(state["episodes"])
        exposures = {}
        for edge in edges:
            mask = rows_for(samples.source, samples.target, (edge.source[0], edge.target[0]))
            exposures[str(edge.identity)] = dict(rows=int(mask.sum()),
                episodes=len({str(i).rsplit("/",1)[0] for i in samples.ids[mask]}))
        probe = run["probe"]["logs"]
        # Compare all realized routed transitions, not just policy-nominated hits.
        details.append(dict(run=file.stem, scenario=run["scenario"], seed_index=idx,
            condition=run["condition"], common_test_seed=seed+90000,
            common_prediction_mse=common_mse, relation_exposures=exposures,
            probe_actions=len(probe), probe_changes=sum(int(p["changed"]) for p in probe),
            probe_target_hits=sum(int(p["target_transition_observed"]) for p in probe),
            source_checkpoint_sha256=sha))
        run["metrics"]["common_final_mse"] = common_mse
        results.append(run)
    groups = {}
    for name in SCENARIOS:
        selected = [d for d in details if d["scenario"] == name]
        if not selected:
            continue
        by = {}
        for condition in sorted({d["condition"] for d in selected}):
            items = sorted((d for d in selected if d["condition"] == condition),key=lambda d:d["seed_index"])
            values = [d["common_prediction_mse"] for d in items]
            by[condition] = dict(mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)) if len(values)>1 else 0.,per_seed=values)
        groups[name] = by
    # The no-probe control must reproduce D across every fresh seed and scenario.
    ablation_checks = []
    for r in results:
        if r["condition"] != "E_no_probe":
            continue
        d = next(x for x in results if (x["scenario"],x["seed_index"],x["condition"]) == (r["scenario"],r["seed_index"],"D"))
        ablation_checks.append(dict(scenario=r["scenario"],seed=r["seed_index"],
            exact=d["integrity"]["trajectory_sha256"] == r["integrity"]["trajectory_sha256"]))
    if not all(c["exact"] for c in ablation_checks):
        raise AssertionError("D versus no-probe trajectory mismatch")
    write_json(folder / "common_evaluation.json",dict(
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime_sha256=lock["code_sha256"], test_seed_offset=90000, episodes_per_test=48,
        by_scenario=groups, details=details, no_probe_checks=ablation_checks,
        interpretation="Final graph, common heldout dataset from the final regime; not mean online error or proof of successful relation recovery."))
    print(f"Common evaluation: {len(details)} runs; {len(ablation_checks)} no-probe checks",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    analyze(p.parse_args().folder)
