"""Resume later operator-binding experiments from the agent's own verified record."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc004.lineage import ROOT, dump

from .experiment import REGISTRY as FIRST_REGISTRY, run_arm
from .observations import prefix


REGISTRY = Path(__file__).parent / "registry/E2_RELATION_INHERITANCE.json"
ARCHIVE = ROOT / "fkc006/results/e1_learner_raw.zip"
WORLD = "T3_000001022"


def tuples(value):
    return tuple(map(tuples, value)) if isinstance(value, list) else value


def candidates_after(first, candidates):
    avoided = {(tuples(f["family"]), tuple(f["binding"])) for a in first["arms"].values()
               for f in a["trials"]}
    return [item for item in candidates if item not in avoided]


def previous_learner(seed):
    with ZipFile(ARCHIVE) as z:
        first = json.loads(z.read(f"learner/{WORLD}_s{seed}.json"))
    if first["world"] != WORLD or first["seed_id"] != seed:
        raise ValueError("Wrong source lineage for continuation")
    return first


def observations(first, config):
    start = process_time_ns()
    archive = first["source"]
    metrics, outputs = prefix(WORLD, archive, first["seed"], config)
    agent, stream, known, candidates = outputs["TOOLS"]
    if json.loads(json.dumps(list(stream.facts.values()))) != first["observed_relations"]:
        raise ValueError("The historical exposure ledger did not reproduce")
    leftover = candidates_after(first, candidates)
    return (metrics, [agent.bank.to_nested(t) for t in stream.raw], known, leftover,
            process_time_ns() - start)


def preflight(config):
    qualification = {}
    for s in config["seed_ids"]:
        first = previous_learner(s)
        _, _, known, candidates, _ = observations(first, config)
        qualification[str(s)] = {"untested_bindings": len(candidates),
                                 "multiply_supported": sum(len(known[f]) >= 2 for f, _ in candidates)}
    return qualification


def branch_pair(s, config, study):
    first = previous_learner(s)
    metrics, raw, known, candidates, setup_ns = observations(first, config)
    tested = first["arms"]["FAMILY"]["trials"]
    known_after = {shape: set(bindings) for shape, bindings in known.items()}
    rejects = Counter()
    for x in tested:
        f, b = tuples(x["family"]), tuple(x["binding"])
        if x["confirmed"]:
            known_after[f].add(b)
        else:
            rejects[f] += 1
    arms = {}
    order = ["CARRY", "RESET"] if s % 2 == 0 else ["RESET", "CARRY"]
    for name in order:
        carry = name == "CARRY"
        arms[name] = run_arm("FAMILY", WORLD, first["source"], study["seed"] + s, config, raw,
                             known_after if carry else known, candidates, rejects if carry else None)
    metrics["TOOLS"]["candidates"] = len(candidates)
    return {**first, "prefix": metrics, "arms": arms, "common_reconstruction_cpu_ns": setup_ns,
            "parent_relation_episode_cpu_ns": first["arms"]["FAMILY"]["total_cpu_ns"]}


def run(out, config, study):
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != study["e1_archive_sha256"]:
        raise ValueError("The E1 learner archive differs from the preregistered source")
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(branch_pair, s, config, study): s for s in config["seed_ids"]}
        for future in as_completed(pending):
            dump(out / f"s{pending[future]}.json", future.result())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    learning = json.loads(FIRST_REGISTRY.read_bytes())["learning"]
    if args.preflight:
        dump(args.out, preflight(learning))
    else:
        run(args.out, learning, json.loads(REGISTRY.read_bytes()))
