"""Generate native operational knowledge and run the separately frozen controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import get_clock_info

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc025.run import reconstruct
from fkc025.source import learned_law

from .operational import close, factored, raw, refine
from .pilot import PHASE, field, primitive
from .trace import induce, matrix_counts, predict, propagate

E1 = json.loads((PHASE / "registry/E1_CONTEXTUAL_BEHAVIOR.json").read_bytes())
E2 = json.loads((PHASE / "registry/E2_TRACE_LAWS.json").read_bytes())
ARMS = ("retained", "reconstructed", "primitive")


def digest(answer):
    return sha256(json.dumps(answer, separators=(",", ":"), sort_keys=True).encode("ascii")).hexdigest()


def learn(out):
    out.mkdir(parents=True, exist_ok=False)
    size, table = primitive()
    flat = [v for row in table for v in row]
    alphabet = E1["rank"] * 2
    cap = E1["state_cap_per_field_arm"]
    for arm in ARMS:
        timing = {}
        if arm == "retained":
            prerequisite = measure(timing, "acquire_prerequisite", learned_law)
        elif arm == "reconstructed":
            prerequisite = measure(timing, "acquire_prerequisite", lambda: reconstruct(size, flat))
        else:
            prerequisite = None
        records = []
        for seed in E1["seeds"]:
            timing_field = {}
            observations = measure(timing_field, "sample_field", lambda: field(
                size, E1["rank"], E1["width"], seed))
            init, step, decode = measure(timing_field, "prepare_execution", lambda: (
                raw(table, observations) if prerequisite is None else factored(table, observations, prerequisite)))
            machine = measure(timing_field, "acquire_behavior", lambda: close(init, step, decode, alphabet, cap))
            record = {"seed": seed, "field": observations, "machine": machine, "timing": timing_field}
            if machine["status"] == "complete":
                quotient = measure(timing_field, "refine_behavior", lambda: refine(machine))
                record["quotient"] = quotient
                record["law"] = measure(timing_field, "induce_trace_law", lambda: induce(
                    quotient["edges"], E2["distribution_cap"]))
                if arm == "primitive":
                    record["unrefined_law"] = measure(timing_field, "induce_unrefined_law", lambda: induce(
                        machine["edges"], E2["distribution_cap"]))
            records.append(record)
        dump(out / f"{arm}.json", {"prerequisite": prerequisite, "timing": timing, "records": records})


def controls(out):
    native = [json.loads((out / f"{arm}.json").read_bytes())["records"] for arm in ARMS]
    lengths = E2["assessment_lengths"]
    output = []
    for batch in zip(*native, strict=True):
        primitive_run = batch[-1]
        new_timings, results = {}, {}
        if primitive_run["machine"]["status"] != "complete":
            output.append({"seed": primitive_run["seed"], "status": "cutoff"})
            continue
        for label, source in (("raw", primitive_run["machine"]), ("quotient", primitive_run["quotient"])):
            edges, profiles = source["edges"], source["profiles"]
            p = measure(new_timings, label + "_propagate", lambda: propagate(edges, profiles, lengths))
            m = measure(new_timings, label + "_matrix", lambda: matrix_counts(edges, profiles, lengths))
            if label == "raw":
                reference = p
            results[label + "_propagate"] = digest(p)
            results[label + "_matrix"] = digest(m)
        for arm, record in zip(ARMS, batch, strict=True):
            if record.get("law", {}).get("status") == "certified":
                def apply():
                    return {str(n): predict(n, record["law"], record["quotient"]["profiles"]) for n in lengths}
                results[arm] = digest(measure(new_timings, arm + "_apply_law", apply))
        if primitive_run.get("unrefined_law", {}).get("status") == "certified":
            def apply_raw():
                return {str(n): predict(n, primitive_run["unrefined_law"],
                                        primitive_run["machine"]["profiles"]) for n in lengths}
            results["unrefined"] = digest(measure(new_timings, "unrefined_apply_law", apply_raw))
        output.append({"seed": primitive_run["seed"], "status": "complete", "counts": reference,
                       "digests": results, "timing": new_timings})
    clocks = {name: vars(get_clock_info(name)) for name in ("perf_counter", "process_time")}
    dump(out / "controls.json", {"records": output, "clocks": clocks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("learn", "controls"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    {"learn": learn, "controls": controls}[args.stage](args.out)
