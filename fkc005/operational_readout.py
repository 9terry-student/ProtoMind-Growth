"""Independently apply the frozen Murskii workloads to the factorial states."""
import argparse
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc003.replay import Query
from fkc004.assess import replay
from fkc004.lineage import ROOT, dump, manifest, read_verified

from .operational import REGISTRY, WORLD


def summarize(raw):
    start = process_time_ns()
    path = ROOT / "fkc004/results/e1_assessment_raw.zip"
    read_verified(path, manifest(path.parent / "SHA256SUMS")[path.name])
    with ZipFile(path) as archive:
        samples = json.loads(archive.read(f"assessment-final/{WORLD}_workload.json"))
    agendas = {name: [Query(**q) for q in qs] for name, qs in samples.items()}
    config = json.loads(REGISTRY.read_bytes())
    rows = {}
    for s in config["seed_ids"]:
        run = json.loads((raw / f"s{s}.json").read_bytes())
        cache = {}

        def checked(snapshot):
            key = json.dumps({k: snapshot[k] for k in ("laws", "R", "bridges", "concepts", "unfold")})
            if key not in cache:
                cache[key] = replay(WORLD, snapshot, agendas)
            return cache[key]["workloads"]

        ref = checked(run["reference"])
        arms = {}
        for name, arm in run["arms"].items():
            stages = {}
            for stage in ("supplied", "bootstrap", "final"):
                data = checked(arm[stage])
                stages[stage] = {}
                for scope, before in ref.items():
                    ids, baseline = set(data[scope]["FULL"]), set(before["FULL"])
                    stages[stage][scope] = {"retained": sorted(ids & baseline),
                                            "lost": sorted(baseline - ids),
                                            "gained": sorted(ids - baseline)}
            arms[name] = {"stages": stages, "actual_cpu_ns": arm["actual_cpu_ns"],
                          "setup_cpu_ns": arm["setup_cpu_ns"]}
        effects = {}
        for stage in ("supplied", "bootstrap", "final"):
            effects[stage] = {}
            for scope in ref:
                e, er, em, erm = (len(arms[a]["stages"][stage][scope]["retained"])
                                  for a in ("E", "E_R", "E_M", "E_R_M"))
                effects[stage][scope] = {"R_without_M": er-e, "M_without_R": em-e,
                                         "R_with_M": erm-em, "M_with_R": erm-er,
                                         "interaction": erm-er-em+e}
        rows[str(s)] = {"reference": ref, "arms": arms, "factorial": effects}
    return {"world": WORLD, "seeds": rows, "assessment_cpu_ns": process_time_ns() - start}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dump(args.output, summarize(args.raw))
