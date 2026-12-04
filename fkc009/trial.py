"""Matched paid development from authenticated FKC-008 stalled vocabularies."""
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

from .experience import collect


PHASE = Path(__file__).parent
REGISTRY = PHASE / "registry/E1_EXPERIENCE.json"
SOURCE_SHA256 = "3e6028813c1b0a9e20e74a458fce4395cb5e24c7d8e3f4ad28821295110bb267"


def parents():
    source = ROOT / "fkc008/results/e1_learner_raw.zip"
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Incorrect FKC-008 learner archive")
    with ZipFile(BytesIO(raw)) as z:
        for i in range(3):
            row = json.loads(z.read(f"development/s{i}.json"))
            seq = row["arms"]["CARRY"]
            if row["seed_id"] != i or len(seq) != 4 or seq[-1]["admission"]["admitted"] is not None:
                raise ValueError("Unexpected source lineage")
            cost = row["inherited_cpu_ns"] + sum(c["actual_cpu_ns"] for c in seq)
            yield i, seq[-1]["final"], cost


def cycle(parent, mode, seed, epoch, cfg):
    start = process_time_ns()
    a = restore(WORLD, parent, seed, cfg)
    a.epoch = epoch
    # The validation stream is generated before the learner proposes any candidates.
    prefix, training = collect(a, seed, cfg, mode, cfg["prefix"],
                               draws=cfg["prefix_draws"])
    built = process_time_ns()
    suffix, validation = collect(a, seed + 1, cfg, mode, cfg["suffix"],
                                 draws=cfg["suffix_draws"])
    experienced = process_time_ns()
    if len(prefix) != cfg["prefix"] or len(suffix) != cfg["suffix"]:
        raise RuntimeError("A paid experience stream did not fill its cohort")
    review = admission(a, prefix, suffix, (), "RAW", cfg, start + cfg["admission_end_ns"])
    accepted = process_time_ns()
    fresh = Search(a, None, "ADAPTIVE", seed + 2, cfg)
    fresh.explore(start + cfg["cpu_ns"])
    end = process_time_ns()
    return {"final": a.snapshot(1.0), "admission": review, "inputs": {
                "prefix": [a.bank.to_nested(t) for t in prefix],
                "suffix": [a.bank.to_nested(t) for t in suffix]},
            "generation": {"prefix": training, "suffix": validation},
            "fresh": fresh.record(), "actual_cpu_ns": end - start,
            "costs_ns": {"restore_and_proposal_experience": built - start,
                         "validation_experience": experienced - built,
                         "admission": accepted - experienced, "fresh_search": end - accepted}}


def run_lineage(i, start, paid, cfg):
    arms = {}
    names = cfg["arms"][i:] + cfg["arms"][:i]
    for mode in names:
        current = start
        completed = []
        for j in range(cfg["cycles"]):
            seed = cfg["seed"] + 1000*i + 10*j
            row = cycle(current, mode, seed, j, cfg)
            current = row["final"]
            completed.append(row)
        arms[mode] = completed
    return {"seed_id": i, "parent_cpu_ns": paid, "arms": arms}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--registry", type=Path, default=REGISTRY)
    arg = p.parse_args()
    config = json.loads(arg.registry.read_bytes())["learning"]
    arg.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = {pool.submit(run_lineage, i, warm, cost, config): i for i, warm, cost in parents()}
        for job in as_completed(runs):
            dump(arg.out / f"s{runs[job]}.json", job.result())
