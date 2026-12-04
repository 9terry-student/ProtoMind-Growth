"""Run the short R/M retention factorial using only archived learner outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import ROOT, dump, manifest, read_verified, run_arm


REGISTRY = Path(__file__).parent / "registry/E1_OPERATIONAL.json"
WORLD = "T3_000001022"


def run_seed(seed_id, source, config):
    if (source["world"], source["seed_id"]) != (WORLD, seed_id):
        raise ValueError("The source record does not match the requested lineage")
    reference = source["arms"]["INHERIT"]["final"]
    k, prims = make_prims(WORLD)
    variants = list(config["arms"].items())
    offset = seed_id % len(variants)
    rows = {}
    for name, (carry_r, carry_m) in variants[offset:] + variants[:offset]:
        snapshot = dict(reference, laws=[a for a in reference["laws"]
                                         if a["kind"] == "axiom" or a["origin"] == "def"])
        if not carry_r:
            snapshot.update(R=[], R_status="RUNNING", R_passive=0, R_deferred=0)
        if not carry_m:
            snapshot["bridges"] = []
        rows[name] = dict(run_arm(k, prims, snapshot, config["arity"],
                                  config["seed"] + seed_id, config["cpu_ns"]),
                          supplied=snapshot)
    return {"world": WORLD, "seed_id": seed_id, "reference": reference, "arms": rows}


def run(out):
    config = json.loads(REGISTRY.read_bytes())
    path = ROOT / "fkc004/results/e1_learner_raw.zip"
    sha, size = manifest(path.parent / "SHA256SUMS")[path.name]
    read_verified(path, (sha, size))
    out.mkdir(parents=True, exist_ok=False)
    with ZipFile(path) as archive, ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {pool.submit(run_seed, s, json.loads(archive.read(f"learner/{WORLD}_s{s}.json")),
                               config): s for s in config["seed_ids"]}
        for future in as_completed(futures):
            dump(out / f"s{futures[future]}.json", dict(future.result(), source_zip_sha256=sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
