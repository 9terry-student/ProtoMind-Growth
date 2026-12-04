"""Paid autonomous construction cycles with a frozen admission rule."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc004.lineage import ROOT, dump
from fkc006.observations import restore
from fkc007.abstraction import admission
from fkc007.experiment import WORLD
from fkc007.search import Search


PHASE = Path(__file__).parent
REGISTRY = PHASE / "registry/E1_DEVELOPMENT.json"


def warm_starts():
    folder = ROOT / "fkc007/results"
    hashes = {name: digest for digest, name in
              (line.split() for line in (folder / "SHA256SUMS").read_text().splitlines())}

    def verified(name):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"Checksum mismatch for {name}")
        return data

    with (ZipFile(BytesIO(verified("e1_learner_raw.zip"))) as prior,
          ZipFile(BytesIO(verified("e2_r1_learner_raw.zip"))) as current):
        for i in range(3):
            a = json.loads(prior.read(f"learner/s{i}.json"))
            b = json.loads(current.read(f"abstraction/s{i}.json"))
            if a["seed_id"] != i or b["seed_id"] != i:
                raise ValueError("Incorrect source lineage")
            raw = b["arms"]["RAW"]
            cpu = (a["parent"]["tool_acquisition_ns"] + a["arms"]["ADAPTIVE"]["actual_cpu_ns"]
                   + raw["admission_cpu_ns"] + raw["search_cpu_ns"])
            yield i, raw["final"], cpu


def generation(agent, seed, cfg, until):
    search = Search(agent, None, "ADAPTIVE", seed, cfg)
    search.explore(until)
    return search


def cycle(parent, arm, seed, epoch, cfg):
    start = process_time_ns()
    agent = restore(WORLD, parent, seed, cfg)
    agent.epoch = epoch
    observed = Search(agent, None, "ADAPTIVE", seed, cfg)
    palettes = observed.palettes()
    for _ in range(cfg["experience_draws"]):
        observed.tick(palettes)
    entry = process_time_ns()
    corpus = list(observed.recent)
    split = cfg["prefix"]
    prefix, suffix = corpus[:split], corpus[split:]
    if len(corpus) != cfg["window"]:
        raise RuntimeError("The learner did not fill its registered experience window")
    if arm == "STOCK":
        agent.experience.extend(prefix)
        installed = agent.abstraction()
        review = {"stock": agent.abstraction_audit,
                  "admitted": agent.concepts[-1] if installed else None}
    else:
        review = admission(agent, prefix, suffix, (), "RAW", cfg, start + cfg["admission_end_ns"])
    after = process_time_ns()
    future = generation(agent, seed + 1, cfg, start + cfg["cpu_ns"])
    end = process_time_ns()
    return {"input_count": len(parent["concepts"]), "final": agent.snapshot(1.0),
            "admission": review, "before": observed.record(), "after": future.record(),
            "costs_ns": {"restoration_experience": entry - start, "admission": after - entry,
                         "successor_search": end - after}, "actual_cpu_ns": end - start}


def lineage(i, warm, acquisition, cfg):
    arms = {}
    names = cfg["arms"][i:] + cfg["arms"][:i]
    for name in names:
        parent = warm
        results = []
        for epoch in range(cfg["cycles"]):
            seed = cfg["seed"] + 1000 * i + 2 * epoch
            result = cycle(parent, name, seed, epoch, cfg)
            if name != "RESET":
                parent = result["final"]
            results.append(result)
        arms[name] = results
    return {"seed_id": i, "inherited_cpu_ns": acquisition, "arms": arms}


def run(out, registry):
    cfg = json.loads(registry.read_bytes())["learning"]
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(lineage, i, warm, cost, cfg): i for i, warm, cost in warm_starts()}
        for job in as_completed(jobs):
            dump(out / f"s{jobs[job]}.json", job.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    args = parser.parse_args()
    run(args.out, args.registry)
