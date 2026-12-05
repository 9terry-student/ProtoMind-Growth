"""Run fixed recursive learning and evaluate it on fresh native experiences."""
import argparse
import json
from pathlib import Path
import platform
from time import get_clock_info

import numpy as np

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.compound import apply_compounds
from fkc018.run import direct_bulk, setup
from fkc018.source import E1 as SOURCE_SETTINGS, inherited as inherited_recipes
from fkc018.transfer import apply_theory, certificate_status, replay_recipes, sample, seed_mask

from .construct import Constructor, discover
from .source import E1, E2, inherited


def repeat_demand(constructor, cases):
    history = []
    frozen = None
    seeds = [seed_mask(case["basis"], constructor.k, constructor.width) for case in cases]
    for _ in range(E2["parameters"]["repetitions"]):
        timing = {}
        run = measure(timing, "demand_hull", lambda: [constructor.inductive_hull(s) for s in seeds])
        if frozen is None:
            frozen = run
        if run != frozen:
            raise ValueError("Demand-driven proof replay differed")
        history.append(timing)
    return {"proofs": frozen, "timings": history}


def learner(output):
    t = {}
    raw, previous = measure(t, "authenticate_theories", inherited)
    source = measure(t, "authenticate_recipes", inherited_recipes)
    k, _, primitive = setup()
    width = SOURCE_SETTINGS["parameters"]["tuple_width"]
    formulas = [{"literals": item["literals"], "mask": int(item["mask"],16)}
                for item in raw["theory"]["formulas"]]
    engine = measure(t, "fixed_constructor", lambda: Constructor(k, width, formulas, primitive))
    prior = previous["rules"]
    lines = {}
    for seed in E1["parameters"]["seeds"]:
        lines[str(seed)] = {
            arm: measure(t, f"discover_{seed}_{arm}", lambda: discover(engine, prior, seed, arm == "recursive"))
            for arm in ("frozen", "recursive")
        }
    cases = measure(t, "fresh_experiences", lambda: sample(k, width, source["context"], source["rules"],
                    E2["parameters"], raw["cases"] + previous["cases"]))
    shared = list(map(int, raw["theory"]["shared_rules"]))
    single_rules = list(map(int, raw["theory"]["primitive_rules"]))
    upper_base = measure(t, "shared_clauses", lambda: apply_theory(cases, formulas, shared, k, width))
    upper_primitive = measure(t, "primitive_clauses", lambda: apply_theory(cases, formulas, single_rules, k, width))
    upper_catalog = measure(t, "archived_compound_inference",
                            lambda: apply_compounds(k, width, prior, cases, upper_base, engine.permutations))
    lower = measure(t, "positive_witness_reuse",
                    lambda: replay_recipes(cases, source["proofs"], k, width, primitive))

    banks = {}
    for seed, branches in lines.items():
        stock = {"founders": branches["frozen"]["theories"][:E1["parameters"]["founders"]],
                 **{arm: data["theories"] for arm,data in branches.items()}}
        banks[seed] = {
            arm: measure(t, f"infer_{seed}_{arm}",
                         lambda: apply_compounds(k, width, models, cases, upper_base, engine.permutations))
            for arm, models in stock.items()
        }
    demand = repeat_demand(engine, cases)
    answers = {"shared": upper_base, "primitive": upper_primitive,
               "catalogue": upper_catalog, "demand": demand["proofs"],
               **{f"{seed}_{arm}": rows for seed, b in banks.items() for arm, rows in b.items()}}
    status = measure(t, "assemble_claims", lambda: {arm: certificate_status(rows, lower)
                                                  for arm, rows in answers.items()})
    output.mkdir(parents=True, exist_ok=False)
    dump(output/"learner.json", {"cases": cases, "construction": lines, "upper": answers,
                                "lower": lower, "certificates": status, "timing": t,
                                "demand_timing": demand["timings"],
                                "environment": {"platform": platform.platform(), "python": platform.python_version(),
                                                "numpy": np.__version__,
                                                "process_clock": vars(get_clock_info("process_time")),
                                                "elapsed_clock": vars(get_clock_info("perf_counter"))}})


def controls(output):
    k, _, primitive = setup()
    cases = json.loads((output/"learner.json").read_bytes())["cases"]
    dump(output/"controls.json", direct_bulk(k, primitive, cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("learner", "controls"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"learner": learner, "controls": controls}[args.arm](args.output)
