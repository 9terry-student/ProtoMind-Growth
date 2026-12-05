"""Run native clause learning and transfer. Primitive controls run separately."""
import argparse
import json
from pathlib import Path
import platform
from time import get_clock_info

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc015.closure import native_closure
from fkc016.learner import measure, minor_construction
from fkc017.context import context, subpower
from fkc017.factor import factor

from .source import E1, E2, WORLD, inherited
from .theory import certify, compact_bound, grammar, operation_table, points, source_types, supports
from .transfer import apply_extensional, apply_theory, certificate_status, replay_recipes, sample


def setup():
    k, operations = make_prims(WORLD)
    if len(operations) != 1 or operations[0][1] != 2:
        raise ValueError("Registered experiment requires the original binary primitive")
    primitive = np.asarray(operations[0][2], dtype=np.intp).ravel()
    return k, operations, primitive


def learn_once():
    times = {}
    k, _, primitive = setup()
    config = E1["parameters"]
    width = config["tuple_width"]
    old = measure(times, "reopen_inherited", inherited)
    catalogue = measure(times, "source_types", lambda: source_types(k, width, old))
    clauses = measure(times, "grammar", lambda: grammar(k, width, config["max_literals"]))
    op = measure(times, "operation_setup", lambda: operation_table(k, width, primitive))
    support = measure(times, "source_support", lambda: supports(clauses, catalogue))
    ids = [i for i, evidence in enumerate(support) if len(evidence) >= config["min_distinct_source_types"]]
    shared = measure(times, "shared_certification", lambda: certify(clauses, ids, op))
    primitive_theory = measure(times, "primitive_certification", lambda: certify(clauses, range(len(clauses)), op))

    anchor = old["anchor"]
    full = (1 << k**width) - 1
    bounds = measure(times, "anchor_diagnostic", lambda: {
        name: compact_bound(clauses, which, anchor, full)
        for name, which in (("syntax", range(len(clauses))), ("primitive", primitive_theory), ("shared", shared))
    })
    cases = measure(times, "fresh_experiences", lambda: sample(k, width, old["context"], old["rules"]))
    learned = measure(times, "shared_inference", lambda: apply_theory(cases, clauses, shared, k, width))
    base = measure(times, "primitive_inference", lambda: apply_theory(cases, clauses, primitive_theory, k, width))
    extensional = measure(times, "extensional_inference", lambda: apply_extensional(cases, catalogue, k, width))
    witnessed = measure(times, "proof_reuse", lambda: replay_recipes(cases, old["proofs"], k, width, primitive))
    statuses = measure(times, "assemble_verdicts", lambda: certificate_status(learned, witnessed))
    saved = measure(times, "package_theory", lambda: {
        "formulas": [{"literals": row["literals"], "mask": format(row["mask"], "x")} for row in clauses],
        "shared_rules": shared, "primitive_rules": primitive_theory,
        "support": {i: support[i] for i in shared},
        "support_passed": len(ids), "source_types": [format(bits, "x") for bits in catalogue],
    })
    return {"theory": saved, "anchor": bounds, "cases": cases, "shared_upper": learned,
            "primitive_upper": base, "extensional_upper": extensional,
            "lower": witnessed, "status": statuses}, times


def repeat(job):
    frozen = None
    timing = []
    for _ in range(E2["parameters"]["repetitions"]):
        output, step = job()
        if frozen is None:
            frozen = output
        if output != frozen:
            raise ValueError("Native deterministic replay disagreed")
        timing.append(step)
    return {"raw": frozen, "timing": timing}


def learner(output):
    run = repeat(learn_once)
    run["environment"] = {"platform": platform.platform(), "python": platform.python_version(),
                          "numpy": np.__version__,
                          "cpu_clock": vars(get_clock_info("process_time")),
                          "wall_clock": vars(get_clock_info("perf_counter"))}
    output.mkdir(parents=True, exist_ok=False)
    dump(output/"learner.json", run)


def cold_once(k, operations, primitive):
    timing = {}
    width = E1["parameters"]["tuple_width"]
    limit = E1["parameters"]["state_cap"]
    ternary = measure(timing, "ternary", lambda: native_closure(k, operations, 3, limit))
    if not ternary["stable"]:
        raise ValueError("Cold ternary cap exhausted")
    native = [item["table"] for item in ternary["operators"]]
    gluing = measure(timing, "gluing", lambda: minor_construction(k, native))
    if not gluing["complete"]:
        raise ValueError("Cold gluing cap exhausted")
    hypotheses = np.asarray(sorted(r["table"] for r in gluing["candidates"]), dtype=np.uint8)
    selected = measure(timing, "context", lambda: context(hypotheses, k)["coordinates"])
    grid = np.array(points(k, 4), dtype=np.intp)
    projected = measure(timing, "projected_proofs", lambda: subpower(k, primitive, grid, selected, limit))
    factored = measure(timing, "factors", lambda: factor(k, np.array(projected["states"]), width))
    return {"key": selected, "rules": factored, "proofs": projected["proofs"]}, timing


def direct_bulk(k, primitive, cases):
    grids = {rank: np.array(points(k, rank), dtype=np.intp) for rank in (3, 4)}

    def exact():
        times = {}
        closures = measure(times, "exact_closures", lambda: [
            subpower(k, primitive, grids[row["rank"]], row["positions"], E1["parameters"]["state_cap"])
            for row in cases])
        return closures, times

    return repeat(exact)


def controls(output):
    k, operations, primitive = setup()
    cases = json.loads((output/"learner.json").read_bytes())["raw"]["cases"]
    direct = direct_bulk(k, primitive, cases)
    cold = repeat(lambda: cold_once(k, operations, primitive))
    prior = inherited()
    for name, expected in (("key", prior["context"]), ("rules", prior["rules"]), ("proofs", prior["proofs"])):
        if json.loads(json.dumps(cold["raw"][name])) != expected:
            raise ValueError(f"Cold source recomputation differs in {name}")
    dump(output/"controls.json", {"direct": direct, "cold_acquisition": cold})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("learner", "controls"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"learner": learner, "controls": controls}[args.arm](args.output)
