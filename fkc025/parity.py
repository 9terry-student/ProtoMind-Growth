"""Time the intervention and its paired reconstruction on frozen child contexts."""
import argparse
import json
from pathlib import Path

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.run import setup

from .refine import refinement
from .source import Q,adapter,learned_law


def run(out):
    clock = {}
    k,_,primitive = setup()
    law = measure(clock,"source_law",learned_law)
    raw = json.loads((out/"native.json").read_bytes())
    times = {}
    for spec in raw["sources"]:
        key = spec["id"]
        children = raw["trees"][key][1:]
        if not children:
            continue
        oracle = measure(clock,key+"_adapter",lambda: adapter(k,primitive,spec,law))
        trials = []
        for iteration in range(Q["timing_repetitions"]):
            stages = {}
            methods = (("retained","model"),("cold","rebuild"))
            if iteration%2:
                methods = tuple(reversed(methods))
            for kind,field in methods:
                def acquire():
                    return [refinement(k,len(spec["field"]),oracle,dict(n["condition"]),
                            n["supplied"] if kind=="retained" else []) for n in children]

                measured = measure(stages,kind,acquire)
                if json.loads(json.dumps(measured))!=[n[field] for n in children]:
                    raise ValueError("Standalone child acquisition differed from the frozen arm")
            trials.append(stages)
        times[key] = trials
    dump(out/"parity.json",{"timings":times,"setup":clock})


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    run(ap.parse_args().out)
