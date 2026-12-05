"""Native mathematical induction and constructive-frontier experiment."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path
import platform
from random import Random
from time import get_clock_info

import numpy as np

from fkc004.lineage import dump
from fkc015.closure import native_closure
from fkc016.learner import measure
from fkc016.source import inherited
from fkc018.run import setup

from .actions import enumerate_actions, semantic_digest
from .learn import discover,oriented
from .packed import columns,control,operation


PHASE = Path(__file__).parent
SETTINGS = json.loads((PHASE/"registry/E2_CONSTRUCTION_FRONTIER.json").read_bytes())["parameters"]


def field(source,k):
    grid = list(product(range(k),repeat=6))
    spans = list(combinations(range(6),source["arity"]))
    maps = {row:i for i,row in enumerate(product(range(k),repeat=source["arity"]))}
    terms = np.array([r["table"] for r in source["operators"]])
    pools = []
    for seed in SETTINGS["field_seeds"]:
        ids = sorted(Random(seed).sample(range(len(grid)),SETTINGS["field_width"]))
        cells = [[maps[tuple(grid[i][j] for j in choice)] for i in ids] for choice in spans]
        signatures = {term.tobytes() for c in cells for term in terms[:,c]}
        pools.append({"seed":seed,"points":ids,"native_signatures":len(signatures)})
    return {"pools":pools,"chosen":max(range(len(pools)),key=lambda i:pools[i]["native_signatures"])}


def learn_run(out):
    timing = {}
    k,prims,primitive = setup()
    source,_ = measure(timing,"native_authentication",inherited)
    base = measure(timing,"primitive_compiler",lambda: discover(k,primitive))
    from_source = measure(timing,"native_compiler",lambda: discover(k,primitive,source))
    no_history = measure(timing,"projection_control",lambda: discover(k,primitive,empty=True))
    rebuilt = measure(timing,"historic_scope_rebuild",lambda: native_closure(k,prims,source["arity"],256))
    if not rebuilt["stable"]:
        raise ValueError("The historical source did not reconstruct")
    recovered = measure(timing,"reconstructed_source_compiler",lambda: discover(k,primitive,rebuilt))
    scope = measure(timing,"generated_field",lambda: field(source,k))
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"learning.json",{"native":from_source,"primitive":base,"projection":no_history,
                              "historical_reconstruction":recovered,"field":scope,"timing":timing,
                              "source_shapes":{"arity":source["arity"],"operators":len(source["operators"]),
                                               "rebuilt_operators":len(rebuilt["operators"])},
                              "environment":{"platform":platform.platform(),"python":platform.python_version(),
                                             "numpy":np.__version__,"cpu_clock":vars(get_clock_info("process_time")),
                                             "elapsed_clock":vars(get_clock_info("perf_counter"))}})


def define_scopes(k,learned):
    shape = learned["field"]
    return {"full4": list(product(range(k),repeat=4)),
            "full5": list(product(range(k),repeat=5)),
            "generated6": [row for i,row in enumerate(product(range(k),repeat=6))
                           if i in shape["pools"][shape["chosen"]]["points"]],
            "full6": list(product(range(k),repeat=6))}


def repeated(job):
    result = None
    samples = []
    for _ in range(SETTINGS["repetitions"]):
        data,clock = job()
        if result is None:
            result = data
        if result!=data:
            raise ValueError("Deterministic experimental repeat changed")
        samples.append(clock)
    return {"raw":result,"timing":samples}


def frontier(out):
    k,_,primitive = setup()
    learnt = json.loads((out/"learning.json").read_bytes())
    native = [r for r in learnt["native"] if r["proof"]["reason"]=="certified"]
    if not native:
        dump(out/"frontier.json",{"abort":"No generally certified action representation"})
        return
    certificate = native[0]
    side = certificate["anchor_side"]
    table = [x if x is not None else 0 for x in certificate["proof"]["merge"]]
    replay = [r for r in learnt["primitive"] if r["proof"]["reason"]=="certified"]
    recovered = {"same_compiler":bool(replay and replay[0]==certificate)}
    if replay and replay[0]!=certificate:
        raise ValueError("Independent primitive reconstruction produced another proof; inspect both")
    for name, assign in define_scopes(k,learnt).items():
        timing = {}
        roots = measure(timing,"packing",lambda: columns(k,assign))
        universe = (1<<len(assign))-1
        primitive_step = measure(timing,"primitive_operator",lambda: operation(k,primitive,universe))
        effects = measure(timing,"effect_operator",lambda: operation(k,oriented(k,primitive,side),universe))
        merge = measure(timing,"merge_operator",lambda: operation(k,table,universe))
        limit = SETTINGS["evaluation_cap"]
        ceiling = SETTINGS["state_cap"]

        def run_compiler():
            stages = {}
            report,rows = measure(stages,"close",lambda: enumerate_actions(roots,effects,merge,side,limit,ceiling))
            report["digest"] = measure(stages,"hash",lambda: semantic_digest(rows,len(assign)))
            return report,stages

        def run_primitive():
            stages = {}
            rows,work,status = measure(stages,"close",lambda: control(roots,primitive_step,limit,ceiling))
            digest = measure(stages,"hash",lambda: semantic_digest(rows,len(assign)))
            return {"states":len(rows),"work":work,"status":status,"digest":digest},stages

        recovered[name] = {"width":len(assign),"rank":len(assign[0]),"setup":timing,
                           "factored":repeated(run_compiler),"direct":repeated(run_primitive)}
    dump(out/"frontier.json",recovered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=("learn","frontier"))
    parser.add_argument("output",type=Path)
    a = parser.parse_args()
    {"learn":learn_run,"frontier":frontier}[a.arm](a.output)
