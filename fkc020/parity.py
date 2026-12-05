"""Run exact closure with the causal experiment's local agenda."""
import argparse
import json
from pathlib import Path

from fkc004.lineage import dump

from .run import encode, experiment
from .witness import Agenda

from fkc016.learner import measure
from fkc018.run import repeat


def run(directory):
    timings = {}
    _,_,_,_,_,engine = measure(timings,"setup",experiment)
    cases = json.loads((directory/"learner.json").read_bytes())["reserved"]

    def closure():
        t = {}
        data = measure(t,"exact_same_kernel", lambda: [
            Agenda(encode(engine.k,engine.width,c),engine.full,engine.product).run([],engine.rows**2)
            for c in cases])
        if not all(x["certificate"] for x in data):
            raise ValueError("An exact local control reached its budget without exhausting the domain")
        return data,t

    result = repeat(closure)
    result["setup"] = timings
    dump(directory/"parity.json",result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    run(ap.parse_args().output)
