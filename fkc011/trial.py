"""Paid two-cycle crossed comparison of admission scope and active organization."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import process_time_ns

from fkc004.lineage import dump
from fkc006.observations import restore
from fkc007.search import Search
from fkc009.experience import collect
from fkc010.source import WORLD, states

from .learner import Active, admission, native_catalog
from .work import execute


PHASE = Path(__file__).parent
REG = PHASE / "registry/E1_LIVE_ORGANIZATION.json"


def common_work(parent, seed, cfg):
    start = process_time_ns()
    a = restore(WORLD, parent, seed, cfg)
    regions = {}
    for i, mode in enumerate(cfg["work_contexts"]):
        terms, _ = collect(a, seed + i, cfg, mode, cfg["work_window"], cfg["work_draws"])
        if len(terms) != cfg["work_window"]:
            raise ValueError("Common work window did not fill")
        regions[mode] = [a.bank.to_nested(t) for t in terms]
    return {"terms": regions, "cpu_ns": process_time_ns() - start}


def cycle(parent, initial_count, scope, organize, seed, cfg, common, epoch):
    start = process_time_ns()
    a = restore(WORLD, parent, seed, cfg)
    a.epoch = epoch
    visible, parent_short, decisions = native_catalog(a, cfg["arity"], organize)
    catalog_done = process_time_ns()
    view = Active(a, visible)
    prefix, proposal_metrics = collect(view, seed, cfg, "BASE", cfg["prefix"], cfg["prefix_draws"])
    validation, validation_metrics = collect(view, seed+1, cfg, "COMPOSE", cfg["validation"],
                                             cfg["validation_draws"])
    if len(prefix) != cfg["prefix"] or len(validation) != cfg["validation"]:
        raise ValueError("A learning window did not fill")
    generation_done = process_time_ns()
    event = admission(a, visible, parent_short, prefix, validation, scope, cfg,
                      start + cfg["admission_end_ns"])
    final_active = visible | ({event["installed"]["sym"]} if event["installed"] else set())
    admission_done = process_time_ns()
    replay = execute(a, final_active, common, initial_count, cfg)
    work_done = process_time_ns()
    fresh = Search(Active(a, final_active), None, "ADAPTIVE", seed+2, cfg)
    fresh.explore(start + cfg["cpu_ns"])
    done = process_time_ns()
    bank = a.bank
    return {"final": a.snapshot(1.0), "starting_active": sorted(visible),
            "final_active": sorted(final_active), "admission": event, "organization": decisions,
            "prefix": [bank.to_nested(t) for t in prefix], "validation": [bank.to_nested(t) for t in validation],
            "generation": {"prefix": proposal_metrics, "validation": validation_metrics}, "work": replay,
            "fresh": fresh.record(), "actual_cpu_ns": done-start,
            "costs_ns": {"restore_catalog_organization": catalog_done-start,
                         "endogenous_experience": generation_done-catalog_done,
                         "scoring_and_admission": admission_done-generation_done,
                         "workload_service": work_done-admission_done, "fresh_search": done-work_done}}


def run_lineage(i, mature, paid, cfg):
    seed = cfg["seed"] + 1000*i
    work = [common_work(mature, seed + 100+10*j, cfg) for j in range(cfg["cycles"])]
    outcomes = {}
    names = cfg["arms"][i:] + cfg["arms"][:i]
    for arm in names:
        scope, mask = arm.split("_")
        parent = mature
        history = []
        for j, workload in enumerate(work):
            batch = cycle(parent, len(mature["concepts"]), scope, mask == "ORGANIZE",
                          seed + 10*j, cfg, workload["terms"], j)
            history.append(batch)
            parent = batch["final"]
        outcomes[arm] = history
    return {"seed_id": i, "inherited_cpu_ns": paid, "blind_work": work, "arms": outcomes}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cfg = json.loads(REG.read_bytes())["learning"]
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(run_lineage, i, s["LATE"], p["LATE"], cfg): i for i, s, p in states()}
        for done in as_completed(jobs):
            dump(args.out / f"s{jobs[done]}.json", done.result())
