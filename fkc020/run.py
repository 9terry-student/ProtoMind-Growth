"""Generate, run and freeze the fixed learning experiment and its controls."""
import argparse
import json
from pathlib import Path
import platform
from time import get_clock_info

import numpy as np

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.run import cold_once, direct_bulk, repeat, setup
from fkc018.theory import mask, radix
from fkc018.transfer import sample
from fkc019.construct import Constructor

from .source import ARMS, PARAMS, ancestors
from .witness import Agenda, admit, ancestral_recipes


def experiment():
    origin, grammar, prior = ancestors()
    k, ops, primitive = setup()
    width = PARAMS["width"]
    compiled = [{"mask": int(f["mask"],16)} for f in grammar]
    return origin, prior, k, ops, primitive, Constructor(k,width,compiled,primitive)


def encode(k, width, case):
    return (np.asarray(case["basis"]) @ radix(k,width)).tolist()


def predict(engine, case):
    seeds = encode(engine.k, engine.width, case)
    return engine.inductive_hull(mask(seeds))


def samples(origin, engine, prior, specifications, count):
    settings = {"seeds": {str(k): s for k,s in specifications.items()}, "contexts_per_rank": count,
                "sample_attempt_cap": PARAMS["sample_attempt_cap"]}
    return sample(engine.k, engine.width, origin["context"], origin["rules"], settings, prior)


def allocate(origin, engine, previous, seed, pilot, reserved):
    count = PARAMS["blocks"] * PARAMS["episodes_per_block"]
    size = PARAMS["contexts_per_episode"]
    sampled = samples(origin, engine, [*previous,*pilot,*reserved], {4: seed}, count*size)
    choices = []
    for begin in range(0, len(sampled), size):
        candidates = sampled[begin:begin+size]
        predictions = [predict(engine,c) for c in candidates]
        scores = [(int(p["mask"],16) & ~mask(encode(engine.k,engine.width,c))).bit_count()
                  for c,p in zip(candidates,predictions,strict=True)]
        index = max(range(len(scores)), key=scores.__getitem__)
        choices.append({"alternatives": candidates, "upper": predictions, "choice": index})
    return choices


def train_arm(choices, founder, retaining, engine):
    library = founder
    snapshots = [library]
    visits = []
    for i,row in enumerate(choices,1):
        chosen = row["choice"]
        case = row["alternatives"][chosen]
        upper = int(row["upper"][chosen]["mask"],16)
        search = Agenda(encode(engine.k,engine.width,case),upper,engine.product)
        result = search.run(library,PARAMS["training_budget"])
        if retaining:
            library = admit(library,result["exploration_recipes"])
        visits.append(result)
        if i % PARAMS["episodes_per_block"] == 0:
            snapshots.append(library)
    return {"snapshots": snapshots, "visits": visits}


def learner(directory):
    timings = {}
    origin, previous, _, _, _, engine = measure(timings,"setup_and_authentication",experiment)
    pilot = measure(timings,"pilot_sampling",lambda: samples(origin,engine,previous,{4: 200010},32))
    probes = measure(timings,"reserve_probes",lambda: samples(origin,engine,[*previous,*pilot],
                  {int(rank):seed for rank,seed in PARAMS["probe_seeds"].items()},PARAMS["probe_per_rank"]))
    inherited = measure(timings,"initial_recipe_extraction",lambda: ancestral_recipes(origin["proofs"]))
    lines = {}
    for seed in PARAMS["seeds"]:
        choices = measure(timings,f"{seed}_select_experiences",
                          lambda: allocate(origin,engine,previous,seed,pilot,probes))
        outcomes = {}
        for arm in ARMS:
            founder = inherited if arm.startswith("inherited") else []
            outcomes[arm] = measure(timings,f"{seed}_{arm}_train",
                        lambda: train_arm(choices,founder,arm.endswith("retain"),engine))
        lines[str(seed)] = {"schedule": choices, "arms": outcomes}
    directory.mkdir(parents=True,exist_ok=False)
    dump(directory/"learner.json",{"lines":lines,"reserved":probes,"pilot":pilot,"inherited":inherited,
              "timing":timings, "environment":{"platform":platform.platform(),"python":platform.python_version(),
              "numpy":np.__version__,"process_clock":vars(get_clock_info("process_time")),
              "elapsed_clock":vars(get_clock_info("perf_counter"))}})


def probe_arm(engine,cases,upper,library,budget):
    return [Agenda(encode(engine.k,engine.width,c),int(p["mask"],16),engine.product).run(library,budget)
            for c,p in zip(cases,upper,strict=True)]


def probe(directory):
    timings = {}
    _,_,_,_,_,engine = measure(timings,"setup",experiment)
    frozen = json.loads((directory/"learner.json").read_bytes())
    cases = frozen["reserved"]
    upper = measure(timings,"upper",lambda: [predict(engine,c) for c in cases])
    results = {}
    for seed,line in frozen["lines"].items():
        weights = {}
        for arm,row in line["arms"].items():
            values = {}
            for budget in PARAMS["probe_budgets"]:
                checkpoints = (range(PARAMS["blocks"]+1) if budget == PARAMS["training_budget"]
                               else (0,PARAMS["blocks"]))
                for cycle in checkpoints:
                    name = f"{budget}_{cycle}"
                    library = row["snapshots"][cycle]
                    values[name] = measure(timings,f"{seed}_{arm}_{name}",
                                            lambda: probe_arm(engine,cases,upper,library,budget))
            weights[arm] = values
        results[seed] = weights
    dump(directory/"probes.json",{"upper":upper,"results":results,"timing":timings})


def controls(directory):
    k,ops,primitive = setup()
    frozen = json.loads((directory/"learner.json").read_bytes())
    direct = direct_bulk(k,primitive,frozen["reserved"])
    cold = repeat(lambda: cold_once(k,ops,primitive))
    if ancestral_recipes(cold["raw"]["proofs"]) != frozen["inherited"]:
        raise ValueError("Native reconstruction changed the inherited recipe bank")
    dump(directory/"controls.json",{"direct":direct,"cold":cold})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=("learner","probe","controls"))
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    {"learner":learner,"probe":probe,"controls":controls}[args.arm](args.output)
