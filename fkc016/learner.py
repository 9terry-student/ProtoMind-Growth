"""Native-only FKC-016 structural research run and cost accounting."""
import argparse
from hashlib import sha256
from pathlib import Path
import platform
from time import get_clock_info, perf_counter_ns, process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc013.source import orbit

from .invariants import assess, from_knowledge, from_primitives, portfolios
from .minors import compatible, glued, slots
from .source import WORLD, inherited


def measure(timings, name, job):
    cpu, wall = process_time_ns(), perf_counter_ns()
    result = job()
    timings[name] = {"cpu_ns": process_time_ns() - cpu, "wall_ns": perf_counter_ns() - wall}
    return result


def minor_construction(k, domains):
    views, scopes = slots(k, 3, 4)
    agreements, visits, complete = compatible(domains, scopes, 24000)
    rows = [{"table": glued(ids, domains, scopes, k**4), "minors": ids}
            for ids in agreements]
    return {"views": views, "complete": complete, "nodes": visits, "candidates": rows}


def scope_split(k, rows):
    reps = sorted({orbit(k, 4, row["table"]) for row in rows})
    return {
        scope: [tuple(row) for row in reps if (sha256(row).digest()[0] < 128) == held_out]
        for scope, held_out in (("development", False), ("holdout", True))
    }


def result_rows(records, tests, by_rule, choices):
    result = {}
    for scope, failures in by_rule.items():
        rows = [{"table": rep, "failed_rules": [], "witness": None} for rep in tests[scope]]
        for rule, failures_for_rule in enumerate(failures):
            for i, proof in failures_for_rule.items():
                rows[i]["failed_rules"].append(rule)
                if rows[i]["witness"] is None:
                    rows[i]["witness"] = {"rule": rule, **proof}
        result[scope] = rows
    return {"rules": records, "portfolios": choices, "orbits": result}


def learner():
    timings = {}
    k, prims = make_prims(WORLD)
    old, _ = measure(timings, "authenticate_source", inherited)
    domains = [x["table"] for x in old["operators"]]
    e1 = measure(timings, "minor_assembly", lambda: minor_construction(k, domains))
    tests = measure(timings, "orbit_partition", lambda: scope_split(k, e1["candidates"]))
    records = measure(timings, "derive_from_knowledge",
                      lambda: from_knowledge(k, (2, 3), domains, 3))
    development = measure(timings, "development_screen",
                          lambda: assess(k, records, tests["development"], 4))
    chosen = measure(timings, "portfolio_selection", lambda: portfolios(development, 8))
    holdout = measure(timings, "holdout_screen", lambda: assess(k, records, tests["holdout"], 4))
    e2 = measure(timings, "certificate_assembly",
                 lambda: result_rows(records, tests, {"development": development, "holdout": holdout}, chosen))
    primitive_ops = [(arity, np.ravel(table).tolist()) for _, arity, table in prims]
    base = measure(timings, "derive_from_primitives",
                   lambda: from_primitives(k, (2, 3), primitive_ops, 3))
    if base != records:
        raise ValueError("Inherited and primitive relation derivations differ")
    return {"e1": e1, "e2": e2}, timings


def run(out):
    clock = {"process_time": vars(get_clock_info("process_time")),
             "perf_counter": vars(get_clock_info("perf_counter"))}
    samples = []
    first, times = learner()
    samples.append(times)
    out.mkdir(parents=True, exist_ok=False)
    dump(out/"learner.json", first)
    for _ in range(4):
        raw, times = learner()
        if raw != first:
            raise ValueError("Structural replay differs")
        samples.append(times)
    dump(out/"learner_timing.json", {"platform": platform.platform(), "python": platform.python_version(),
                                    "numpy": np.__version__, "clocks": clock, "samples": samples})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
