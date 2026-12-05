"""Infer and assess the registered primitive-only sufficient closure law."""
import argparse
from itertools import product
import json
from pathlib import Path
from random import Random

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc027.schemas import variables
from fkc027.terms import freeze

from .condition import inductive, permit
from .run import math_table, primitive
from .source import HERE, SPEC, histories

D1 = json.loads((HERE / "registry/D1_SHARED_CLOSURE.json").read_bytes())


def discover(table):
    axes = range(len(table))
    observed = []
    for z in axes:
        absorbing = []
        escaping = []
        for x in axes:
            for left, right in ((z, x), (x, z)):
                result = table[left][right]
                if result != z:
                    absorbing.append([left, right, result])
        for a, b in product(axes, repeat=2):
            result = table[a][b]
            if result not in {a, b, z}:
                escaping.append([a, b, result])
        observed.append({"element": z, "nonabsorbing": next(iter(absorbing), None),
                         "escaping": next(iter(escaping), None),
                         "absorption_tests": 2 * len(table), "cover_tests": len(table) ** 2})
    return {"observations": table, "tested": observed,
            "admitted": [a["element"] for a in observed if a["nonabsorbing"] is None and a["escaping"] is None]}


def substitute(term, old, new):
    if isinstance(term, int):
        return new if term == old else term
    return tuple(substitute(x, old, new) for x in term)


def held():
    for history in histories():
        cases = {}
        for event in history["evidence"]:
            if event["window"] < D1["start_window"]:
                continue
            lift = event.get("lift")
            if lift is None or lift["counterexample"] is None:
                continue
            lhs, rhs = freeze(lift["proposal"])
            a, b = freeze(event["pair"])
            hole, = (variables(lhs) | variables(rhs)) - (variables(a) | variables(b))
            cases.setdefault((lhs, rhs, hole), event["event"])
        sampled = Random(history["seed"] + D1["sample_seed"]).sample(
            list(cases.items()), min(len(cases), D1["cases_per_lineage"]))
        for (lhs, rhs, hole), number in sorted(sampled, key=lambda e: e[1]):
            other = next(a for a in range(SPEC["rank"]) if a != hole)
            shape = (("balanced", lhs, rhs), ("right_erased", lhs, substitute(rhs, hole, other)),
                     ("both_erased", substitute(lhs, hole, other), substitute(rhs, hole, other)))
            for label, left, right in shape:
                yield {"seed": history["seed"], "event": number, "variant": label,
                       "proposal": (left, right), "hole": hole}


def diagnostic(path):
    scopes = list(held())
    table = math_table()
    timings = []
    result = None
    for rep in range(D1["repetitions"]):
        stages = {}
        found = measure(stages, "acquire_carrier_law", lambda: discover(table))

        def symbolic():
            return [bool(found["admitted"]) and all(role["hole"] in variables(t) for t in role["proposal"])
                    for role in scopes]

        def exact():
            executor = primitive()
            out = []
            for role in scopes:
                condition = permit(executor, role)
                out.append({"condition": condition, "blockers": inductive(condition, table)})
            return out, {"paid_products": executor.calls, "cache_hits": executor.hits}

        if rep % 2 == 0:
            symbolic_result = measure(stages, "transfer_certificate", symbolic)
            exact_result, work = measure(stages, "compile_and_check_all", exact)
        else:
            exact_result, work = measure(stages, "compile_and_check_all", exact)
            symbolic_result = measure(stages, "transfer_certificate", symbolic)
        observations = [{"role": role, "proof": decision, **evidence}
                        for role, decision, evidence in zip(scopes, symbolic_result, exact_result, strict=True)]
        current = {"learner": found, "observations": observations, "work": work}
        if result is not None and result != current:
            raise ValueError("Held proof and exact reconstruction were not deterministic")
        result = current
        timings.append(stages)
    dump(path / "shared.json", {**result, "timing": timings})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    diagnostic(parser.parse_args().out)
