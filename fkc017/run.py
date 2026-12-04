"""Run native theory construction, with direct controls in a separate process."""
import argparse
import json
from pathlib import Path
import platform
from random import Random
from time import get_clock_info

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc015.closure import native_closure
from fkc016.learner import measure, minor_construction
from fkc016.source import WORLD

from .context import context, match, prefix_profile, subpower
from .factor import factor, format_results, partition, screen, select
from .source import E1, E2, hypotheses


def experiment_settings():
    parms = E1["parameters"]
    arity = parms["arity"]
    k, primitives = make_prims(WORLD)
    if len(primitives) != 1 or primitives[0][1] != 2:
        raise ValueError("Registered implementation expects a single binary primitive")
    grid = np.indices((k,)*arity, dtype=np.uint8).reshape(arity, -1).T
    primitive = np.asarray(primitives[0][2], dtype=np.uint8).ravel()
    return k, primitives, grid, primitive


def closure_assessment(tables, k, grid, primitive, chosen, times):
    relation = measure(times, "subpower", lambda: subpower(k, primitive, grid, chosen,
                                                           E1["parameters"]["state_cap"]))
    states = np.asarray(relation["states"], dtype=np.uint8)
    verdicts = measure(times, "validate_decode", lambda: match(tables, states, chosen))
    return {"context": chosen, "closure": relation, "verdicts": verdicts}


def learned_arm(k, grid, primitive, seed=None, matched_width=None):
    times = {}
    tables = measure(times, "authenticate_and_load", hypotheses)
    if matched_width is None:
        selection = measure(times, "context_selection", lambda: context(tables, k, seed))
        chosen = selection["coordinates"]
    else:
        def choose_fixed():
            order = list(range(len(grid)))
            Random(seed).shuffle(order)
            return order[:matched_width]
        chosen = measure(times, "context_selection", choose_fixed)
        selection = None
    result = closure_assessment(tables, k, grid, primitive, chosen, times)
    if selection is not None:
        result["prefix"] = measure(times, "prefix_diagnostic",
                                   lambda: prefix_profile(tables, result["closure"]["states"], chosen))
    result["selection"] = selection
    return result, times


def repeat(job):
    stable = None
    timings = []
    for _ in range(E1["parameters"]["repetitions"]):
        result, time = job()
        if stable is None:
            stable = result
        if result != stable:
            raise ValueError("Non-deterministic output")
        timings.append(time)
    return {"raw": stable, "timings": timings}


def factor_study(tables, learned, k):
    t = {}
    key = learned["context"]
    closure = np.asarray(learned["closure"]["states"], dtype=np.uint8)
    config = E2["parameters"]
    cohorts = measure(t, "orbit_partition", lambda: partition(k, E1["parameters"]["arity"], tables))
    rules = measure(t, "derive", lambda: factor(k, closure, config["factor_width"]))
    dev = measure(t, "development_screen", lambda: screen(k, key, rules, tables[cohorts["development"]]))
    chosen = measure(t, "select", lambda: select(dev, config["portfolio_cap"]))
    hold = measure(t, "holdout_screen", lambda: screen(k, key, rules, tables[cohorts["holdout"]]))
    results = measure(t, "certificate_assembly",
                      lambda: format_results(key, rules, cohorts, {"development": dev, "holdout": hold},
                                             chosen, tables))
    return {"raw": results, "timings": t}


def learner(output):
    k, _, grid, primitive = experiment_settings()
    learned = repeat(lambda: learned_arm(k, grid, primitive))
    width = len(learned["raw"]["context"])
    controls = {}
    for seed in E1["parameters"]["uniform_seeds"]:
        controls[str(seed)] = {
            "matched_width": repeat(lambda: learned_arm(k, grid, primitive, seed, width)),
            "injective": repeat(lambda: learned_arm(k, grid, primitive, seed)),
        }
    output.mkdir(parents=True, exist_ok=False)
    tables = hypotheses()
    dump(output/"learner.json", {
        "active": learned, "fixed": controls, "factor": factor_study(tables, learned["raw"], k),
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "process_clock": vars(get_clock_info("process_time")),
                        "wall_clock": vars(get_clock_info("perf_counter"))},
    })


def controls(output):
    k, prims, grid, primitive = experiment_settings()
    tables = hypotheses()

    def direct():
        t = {}
        result = closure_assessment(tables, k, grid, primitive, list(range(len(grid))), t)
        return result, t

    def cold():
        t = {}
        old = measure(t, "native_ternary", lambda: native_closure(k, prims, 3, E1["parameters"]["state_cap"]))
        if not old["stable"]:
            raise ValueError("Native ternary closure did not complete")
        base = [row["table"] for row in old["operators"]]
        constructed = measure(t, "minor_gluing", lambda: minor_construction(k, base))
        if not constructed["complete"]:
            raise ValueError("Native gluing did not complete")
        rows = measure(t, "canonical_order", lambda: sorted(row["table"] for row in constructed["candidates"]))
        if not np.array_equal(rows, tables):
            raise ValueError("Cold-start source differs from the authenticated inheritance")
        return {"ternary": len(base), "reconstructed": len(rows)}, t

    dump(output/"controls.json", {"direct": repeat(direct), "cold_recomputation": repeat(cold)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("learner", "controls"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"learner": learner, "controls": controls}[args.arm](args.output)
