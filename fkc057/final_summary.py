"""Audit preserved raw pairs and derive descriptive FKC-057 reporting scopes."""
import argparse
from collections import Counter
import gzip
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc046.run import blob
from fkc054.run import validate_checkpoint
from .run import plan_for
from .verify import summarize

BASE = Path(__file__).parent / "results"


def read(name, result_root=BASE):
    return json.loads((result_root / name).read_bytes())


def collect():
    p = plan_for("confirmatory")
    v = read("confirmatory_verification.json")
    receipts = read("confirmatory_archive_receipts.json")
    table, costs, seen, pos = [], Counter(), Counter(), Counter()
    chosen = None
    for report, receipt in zip(v["lineages"], receipts, strict=True):
        s = report["seed"]
        if receipt["seeds"] != [s] or report["verified_end"] != p["periods"]:
            raise ValueError("raw/independent report mismatch")
        path = BASE / receipt["name"]
        if sha256(path.read_bytes()).hexdigest() != receipt["sha256"] or path.stat().st_size != receipt["bytes"]:
            raise ValueError("changed preserved lineage container")
        previous = p["anchor"][str(s)]
        with ZipFile(path) as z:
            if len(receipt["members"]) != len(z.namelist()) or set(z.namelist()) != set(receipt["members"]):
                raise ValueError("changed preserved member set")
            for end in p["blocks"]:
                files = [f"{s}/shared-P{end}.{k}.json.gz" for k in ("checkpoint", "trace")]
                b, t = [z.read(f) for f in files]
                if any(sha256(data).hexdigest() != receipt["members"][name]
                       for name, data in zip(files, (b, t), strict=True)):
                    raise ValueError("changed preserved atomic-pair bytes")
                cp, trace = [json.loads(gzip.decompress(x)) for x in (b, t)]
                validate_checkpoint(cp, cp["identity"], "shared", previous, end)
                if cp["identity"]["seed"] != s or cp["trace_sha256"] != sha256(t).hexdigest():
                    raise ValueError("broken preserved atomic pair")
                costs["acquisition_cpu_s_sum"] += trace["acquisition"]["cpu_s"]
                costs["acquisition_worker_wall_s_sum"] += trace["acquisition"]["wall_s"]
                costs["process_maxrss_kib"] = max(costs["process_maxrss_kib"], trace["maxrss_process_kib"])
                previous = end
        if cp["state_digest"] != report["end_state_digest"]:
            raise ValueError("latest independent digest differs")
        scopes = {}
        dup = {"donor": set(), "self": set()}
        for epoch, o in sorted(report["outcomes"].items(), key=lambda x: int(x[0])):
            parts = {k: len(o[k+"_only_supported"]) for k in ("donor", "self")}
            scopes[epoch] = {**parts, "matches": o["inputs"]["matches"],
                             "exact_size_matches": sum(x["size_distance"] == [0, 0] for x in o["matching"]),
                             "tool_overlap": o["inputs"]["shared_tools"]}
            for lane in dup:
                forms = {x["child"] for x in o[lane+"_only_supported"]}
                if len(forms) != parts[lane]:
                    raise ValueError("unexpected duplicate keys within one readout")
                dup[lane] |= forms
                seen[lane] += parts[lane]
                pos[lane] += int(parts[lane] > 0)
            if s == 54101 and epoch == "100":
                e = o["donor_only_supported"][0]
                selected, = (x for x in o["matching"] if x["donor"]["key"] in e["supplied_parents"])
                chosen = {"recipient": s, "donor": report["donor_seed"], "period": int(epoch),
                          "witness": e, "selected_mapped_donor_and_self_match": selected}
        table.append({"seed": s, "donor": report["donor_seed"], "initial_period": p["anchor"][str(s)],
                      "readouts": scopes, "distinct_local_representation_keys_across_readouts": {k: len(d) for k,d in dup.items()}})
    if not v["complete"] or seen != Counter({k: v[k+"_only_supported"] for k in seen}):
        raise ValueError("inconsistent complete summary")
    sensitivity = summarize(p, [r for r in v["lineages"] if r["seed"] != 54121])
    sensitivity.pop("lineages")
    sensitivity["registered_H1_numeric_threshold_met_in_subset"] = (
        len(sensitivity["donor_only_supported_positive_lineages"]) >= p["H1_min_independent_recipients"])
    return {"cohort": "confirmatory", "run_procedure": "FULL_SET_WITH_DISCLOSED_PINNED_P88_STARTUP_ADAPTER",
            "original_entry_point_sensitivity_not_full_cohort": sensitivity, "per_seed": table,
            "occurrences": seen, "positive_readouts": pos,
            "distinct_local_keys_summed_within_lineages": {
                k: sum(x["distinct_local_representation_keys_across_readouts"][k] for x in table)
                for k in seen}, "costs": costs, "example": chosen}


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("output", type=Path)
    with a.parse_args().output.open("xb") as f:
        f.write(blob(collect())+b"\n")
