"""Time single-action deployment without an experimental agenda fork."""
import argparse
import json
from pathlib import Path

import numpy as np

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.theory import mask, radix

from .agenda import begin, early, feature_vector, finish, preparations
from .policy import nearest, should_replay
from .run import foundations
from .source import PARAMS


def deploy(cases,upper,ctor,compiled,recipes,budget,kind,memory):
    codec = radix(ctor.k,ctor.width)
    static = kind=="deferred" or (kind=="global" and should_replay([r["label"] for r in memory]))
    outcomes,flags = [],[]
    for c,p in zip(cases,upper,strict=True):
        base = (np.array(c["basis"])@codec).tolist()
        if kind=="early":
            outcomes.append(early(base,int(p["mask"],16),ctor.product,recipes,budget))
            flags.append(True)
            continue
        agenda = begin(base,int(p["mask"],16),ctor.product,budget)
        use = static
        if kind=="local":
            signature = feature_vector(agenda,compiled)
            use = should_replay([label for _,label in nearest(memory,signature)])
        flags.append(use)
        outcomes.append(finish(agenda,recipes,use,budget))
    return flags,outcomes


def run(directory):
    _,_,recipes,k,_,ctor = foundations()
    compiled = preparations(recipes)
    frozen = json.loads((directory/"learner.json").read_bytes())
    probes = json.loads((directory/"probes.json").read_bytes())["response"]
    cases = frozen["reserved"]
    codec = radix(k,ctor.width)

    def bounds():
        return [ctor.inductive_hull(mask(np.array(row["basis"])@codec)) for row in cases]

    timings = []
    for _ in range(PARAMS["timing_repetitions"]):
        clock = {}
        proofs = measure(clock,"upper_bound_construction",bounds)
        for b in PARAMS["probe_budgets"]:
            label = str(b)
            old = probes[label]
            if json.loads(json.dumps(proofs)) != [r["upper"] for r in old["profiles"]]:
                raise ValueError("The standalone upper-bound proofs changed")
            for kind,results in old["controls"].items():
                _,realized = measure(clock,f"{b}_{kind}",lambda: deploy(
                    cases,proofs,ctor,compiled,recipes,b,kind,[]))
                if realized!=results:
                    raise ValueError("Standalone baseline changed its constructive result")
            for seed,line in frozen["lines"].items():
                for policy,records in line["acquisitions"].items():
                    memory = [r["evidence"] for r in records]
                    for gate in ("local","global"):
                        chosen,realized = measure(clock,f"{b}_{seed}_{policy}_{gate}",lambda: deploy(
                            cases,proofs,ctor,compiled,recipes,b,gate,memory))
                        expected = old["decisions"][seed][policy][str(PARAMS["cycles"])][gate]
                        observations = [old["controls"]["deferred" if use else "fresh"][i]
                                        for i,use in enumerate(chosen)]
                        if chosen!=expected or realized!=observations:
                            raise ValueError("Standalone deployed gate changed its learned decision")
        timings.append(clock)
    dump(directory/"standalone.json",{"timings":timings})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    run(parser.parse_args().directory)
