"""Test whether reusable tool-level relationships support the next discoveries."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc004.lineage import ROOT, dump, manifest, read_verified
from fkc005.concepts import stock_scores

from .observations import Observations, instance, prefix, restore, supported_relationship


REGISTRY = Path(__file__).parent / "registry/E1_RELATIONS.json"
SOURCE = ROOT / "fkc005/results/e2_learner_raw.zip"


def source(world, index, *, record=False):
    read_verified(SOURCE, manifest(SOURCE.parent / "SHA256SUMS")[SOURCE.name])
    with ZipFile(SOURCE) as z:
        data = json.loads(z.read(f"construction/{world}_s{index}.json"))
    if (data["world"], data["seed_id"]) != (world, index):
        raise ValueError("Wrong originating tool lineage")
    arm = data["arms"]["EXPERIENCE"]
    return arm if record else arm["final"]


def run_arm(arm, world, snap, seed, config, raw, initial_families, candidates, prior_rejections=None):
    start = process_time_ns()
    agent = restore(world, snap, seed, config)
    bank = agent.bank
    inherited = len(agent.concepts)
    inherited_symbols = {c["sym"] for c in agent.concepts}
    history = Observations(agent, config["arity"], config["max_size"], config["relation_cap"])
    base_raw = [bank.from_nested(t) for t in raw[-config["window"]:]]
    # Maintain a common reference for attributing new classes during live reuse.
    for t in base_raw:
        table = history.evaluator.ev(t).tobytes()
        history.seen.add(t)
        history.representatives[table][bank.sym[t]] = t
    history.raw.extend(base_raw)
    # A separately seeded order is shared between the two proposal policies.
    order = agent.rng.permutation(len(candidates)).tolist()
    families = {shape: set(bindings) for shape, bindings in initial_families.items()}
    observed_support = {shape: len(v) for shape, v in initial_families.items()}
    rejections = Counter(prior_rejections or {})
    experience_routes = []
    agent.experience = deque(maxlen=config["window"] + 2 * config["windows"] * config["window_trials"])
    promoted = set()
    trials = []
    costs = {"setup_cpu_ns": process_time_ns() - start, "construction_cpu_ns": 0,
             "selection_cpu_ns": 0, "verification_cpu_ns": 0, "abstraction_cpu_ns": 0,
             "diagnostic_cpu_ns": 0}

    def prefer(idx):
        shape, _ = candidates[idx]
        ok, bad = len(families[shape]), rejections[shape]
        return (ok >= 2, (ok + 1) / (ok + bad + 2), ok)

    def initial_preference(idx):
        shape, _ = candidates[idx]
        ok = observed_support[shape]
        return (ok >= 2, (ok + 1) / (ok + 2), ok)

    def experience(n):
        t0 = process_time_ns()
        history.collect(n, record=False)
        costs["construction_cpu_ns"] += process_time_ns() - t0

    for window in range(config["windows"]):
        experience(config["window_proposals"])
        for _ in range(min(config["window_trials"], len(order))):
            t0 = process_time_ns()
            idx = max(order, key=prefer) if arm == "FAMILY" else order[0]
            costs["selection_cpu_ns"] += process_time_ns() - t0
            t0 = process_time_ns()
            changed_priority = arm == "FAMILY" and idx != max(order, key=initial_preference)
            costs["diagnostic_cpu_ns"] += process_time_ns() - t0
            t0 = process_time_ns()
            order.remove(idx)
            shape, binding = candidates[idx]
            before = len(families[shape])
            l, r = instance(bank, shape, binding)
            costs["selection_cpu_ns"] += process_time_ns() - t0
            t0 = process_time_ns()
            valid = agent.valid(l, r)
            if valid is None:
                raise ValueError("Candidate exceeded the native exact verification scope")
            values = agent.evaluator(config["arity"]).ev(l) if valid else None
            confirmed = bool(valid and supported_relationship(agent, l, r, values))
            if confirmed:
                families[shape].add(binding)
                experience_routes.extend((l, r))
                promoted.add(shape)
            else:
                rejections[shape] += 1
            costs["verification_cpu_ns"] += process_time_ns() - t0
            trials.append({
                "window": window, "family": shape, "binding": binding,
                "equation": [bank.to_nested(l), bank.to_nested(r)],
                "target_equal": valid, "confirmed": confirmed,
                "initial_support": observed_support[shape], "support_at_proposal": before,
                "depends_on_newly_confirmed_binding": before > observed_support[shape],
                "priority_changed_by_trials": changed_priority,
                "variables": len(set(bank.var_order(l)) | set(bank.var_order(r))),
                "cross_tool": len((agent.tool_symbols(l) | agent.tool_symbols(r))
                                  & inherited_symbols) >= 2,
            })
        t0 = process_time_ns()
        # Keep the paired learning gate fixed. The only new inputs to it are
        # concrete consequences verified by this branch in earlier steps.
        raw_window = history.raw[-config["window"]:]
        raw_candidates, _ = stock_scores(agent, raw_window)
        costs["diagnostic_cpu_ns"] += process_time_ns() - t0
        t0 = process_time_ns()
        agent.experience.clear()
        agent.experience.extend(raw_window + experience_routes)
        if agent.abstraction():
            c = agent.concepts[-1]
            body = bank.from_nested(c["body"])
            agent.abstraction_audit[-1]["passes_raw_scoring_without_routes"] = any(
                p == body for _, _, p in raw_candidates)
        costs["abstraction_cpu_ns"] += process_time_ns() - t0
        agent.epoch += 1
    experience(config["post_proposals"])
    return {"arm": arm, "inherited_tools": inherited, "costs": costs, "trials": trials,
            "final": agent.snapshot(1.0), "abstraction": agent.abstraction_audit,
            "observation": history.counts(), "tool_classes": dict(history.tool_classes),
            "tool_examples": dict(history.examples), "confirmed_families": len(promoted),
            "total_cpu_ns": process_time_ns() - start}


def lineage(world, index, config):
    parent = source(world, index, record=True)
    snap = parent["final"]
    seed = config["seed"] + config["worlds"].index(world) * 10 + index
    history, outputs = prefix(world, snap, seed, config)
    agent, stream, families, candidates = outputs["TOOLS"]
    raw = [agent.bank.to_nested(t) for t in stream.raw]
    orders = ["FAMILY", "FLAT"] if index % 2 == 0 else ["FLAT", "FAMILY"]
    arms = {mode: run_arm(mode, world, snap, seed + 100, config, raw, families, candidates)
            for mode in orders}
    return {"world": world, "seed_id": index, "seed": seed, "prefix": history,
            "source": snap, "parent_acquisition_cpu_ns": parent["actual_cpu_ns"],
            "observed_relations": list(stream.facts.values()), "arms": arms}


def run(out):
    config = json.loads(REGISTRY.read_bytes())["learning"]
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        pending = {pool.submit(lineage, w, i, config): (w, i)
                   for w in config["worlds"] for i in config["seed_ids"]}
        for f in as_completed(pending):
            w, i = pending[f]
            dump(out / f"{w}_s{i}.json", f.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
