"""Generate candidate-free, independently seeded utility evidence streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time_ns

from fkc004.lineage import dump
from fkc006.observations import restore
from fkc009.experience import collect

from .source import CONTEXTS, REGISTRY, STAGES, WORLD, states


def terms(agent, seed, cfg, mode, window, draws):
    began = process_time_ns()
    items, info = collect(agent, seed, cfg, mode, window, draws)
    if len(items) != window:
        raise ValueError("A registered experience window did not fill")
    return {"terms": [agent.bank.to_nested(t) for t in items], "metrics": info,
            "cpu_ns": process_time_ns() - began}


def streams(seed_id, snapshots, past, cfg):
    datasets = {}
    for j, stage in enumerate(STAGES):
        seed = cfg["seed"] + 1000 * seed_id + 100 * j
        t0 = process_time_ns()
        agent = restore(WORLD, snapshots[stage], seed, cfg)
        restore_cpu = process_time_ns() - t0
        prefixes = {mode: terms(agent, seed + 1 + i, cfg, mode, cfg["prefix"],
                                cfg["prefix_draws"])
                    for i, mode in enumerate(cfg["proposal_contexts"])}
        data = {}
        for i, mode in enumerate(CONTEXTS):
            f = seed + 10 * (i + 1)
            repeat = [terms(agent, f + k, cfg, mode, cfg["window"] // 3,
                            cfg["draws"] // 3) for k in range(1, 4)]
            data[mode] = {
                "SINGLE": terms(agent, f, cfg, mode, cfg["window"], cfg["draws"]),
                "REPEAT": repeat,
                "future": [terms(agent, f + 4 + k, cfg, mode, cfg["window"], cfg["draws"])
                           for k in range(cfg["future_rounds"])],
            }
        datasets[stage] = {"prefixes": prefixes, "cohorts": data, "restore_cpu_ns": restore_cpu}
    return {"seed_id": seed_id, "acquisition_cpu_ns": past, "stages": datasets}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cfg = json.loads(REGISTRY.read_bytes())["learning"]
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(streams, i, snapshots, past, cfg) for i, snapshots, past in states()]
        for i, job in enumerate(jobs):
            dump(args.out / f"s{i}.json", job.result())
