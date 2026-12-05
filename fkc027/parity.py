"""Paired rebuild diagnostic that preserves the execution memo."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from fkc004.lineage import dump
from fkc016.learner import measure

from .pilot import PHASE
from .run import E1, learn

D1 = json.loads((PHASE / "registry/D1_WARM_RECONSTRUCTION.json").read_bytes())


def scientific_digest(record):
    behavior = [{k: v for k, v in event.items() if k not in {"calls", "hits", "queries"}}
                for event in record["evidence"]]
    return sha256(json.dumps(behavior, separators=(",", ":"), sort_keys=True).encode("ascii")).hexdigest()


def paired(path):
    expected = json.loads((path / "live.json").read_bytes())["records"]
    checks = {x["seed"]: scientific_digest(x) for x in expected}
    records, reps = [], []
    for i in range(D1["repetitions"]):
        samples = []
        for seed in E1["seeds"]:
            names = ("live", "rebuild") if i % 2 == 0 else ("rebuild", "live")
            timing, numbers = {}, {}
            for name in names:
                study = measure(timing, name, lambda: learn(seed, name, cold_execution=False))
                digest = scientific_digest(study)
                if digest != checks[seed]:
                    raise ValueError("The cache diagnostic changed the scientific trajectory")
                e = study["evidence"][-1]
                numbers[name] = {"digest": digest, **{k: e[k] for k in ("calls", "hits", "queries")}}
                if not i and name == "rebuild":
                    records.append(study)
            samples.append({"seed": seed, "timing": timing, "meters": numbers})
        reps.append(samples)
    dump(path / "warm.json", {"records": records, "repetitions": reps})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    paired(parser.parse_args().out)
