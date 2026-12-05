"""Native refinement, frozen completion probes and direct controls."""
import argparse
from itertools import combinations,product
import json
from pathlib import Path
from random import Random

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.run import setup
from fkc022.learn import discover
from fkc022.packed import columns,control,operation
from fkc023.learn import induce

from .refine import answer,includes,investigate
from .source import P,Q,adapter,learned_law,native_fields


def reconstruct(k,primitive):
    proof = next(q for q in (induce(k,primitive,a) for a in discover(k,primitive))
                 if q["status"]=="certified_conjunction")
    return json.loads(json.dumps(proof))


def learner(directory):
    times = {}
    k,_,primitive = setup()
    law = measure(times,"authenticate_prior_law",learned_law)
    rebuilt = measure(times,"primitive_reconstruction",lambda: reconstruct(k,primitive))
    if rebuilt!=law:
        raise ValueError("The native oracle cannot be cheaply reconstructed in this scope")
    fields = measure(times,"native_source_fields",lambda: native_fields(k))
    tasks = {}
    for spec in fields:
        key = spec["id"]
        oracle = measure(times,key+"_adapter",lambda: adapter(k,primitive,spec,law))
        tasks[key] = measure(times,key+"_adaptive",lambda: investigate(k,len(spec["field"]),oracle))
    directory.mkdir(parents=True,exist_ok=False)
    dump(directory/"native.json",{"sources":fields,"law_reconstructed":rebuilt==law,"trees":tasks,"timing":times})


def requests(tree,index):
    root = tree[0]["model"]
    if root["status"]!="exact":
        raise ValueError("Probe domains require a fully calibrated root in this protocol")
    size = len(root["domains"])
    rng = Random(Q["held_seed"]+index)
    held = []
    for _ in range(Q["held_queries_per_source"]):
        chosen = sorted(rng.sample(range(size),rng.randint(1,size-1)))
        held.append([(i,rng.choice(root["domains"][i])) for i in chosen])
    return held


def probes(directory):
    data = json.loads((directory/"native.json").read_bytes())
    timing = {}
    out = {}
    for i,spec in enumerate(data["sources"]):
        key = spec["id"]
        tree = data["trees"][key]
        held = requests(tree,i)
        cold = measure(timing,key+"_root_only",lambda: [answer(tree,dict(p),False) for p in held])
        branch = measure(timing,key+"_conditional",lambda: [answer(tree,dict(p)) for p in held])
        out[key] = {"pins":held,"root":cold,"tree":branch}
    dump(directory/"probes.json",{"results":out,"timing":timing})


def explicit(k,primitive,field):
    width = len(field)
    apply = operation(k,primitive,(1<<width)-1)
    rows,work,status = control(columns(k,field),apply,k**(2*width),k**width)
    if status!="complete":
        raise ValueError("The small exact primitive control exhausted its cap")
    result = sorted(tuple(next(v for v,mask in enumerate(row) if mask&(1<<p))
                          for p in range(width)) for row in rows)
    return result,work


def uniform_ladder(rows,width):
    known = set(rows)
    domains = [sorted({r[i] for r in rows}) for i in range(width)]
    counts = []
    for arity in range(1,width+1):
        scopes = list(combinations(range(width),arity))
        evidence = {i:{tuple(r[j] for j in i) for r in rows} for i in scopes}
        present = 0
        for probe in product(*domains):
            if all(tuple(probe[j] for j in s) in evidence[s] for s in scopes):
                present += 1
        counts.append({"arity":arity,"retained":present,"scopes":len(scopes)})
        if present==len(known):
            return counts
    raise ValueError("No exact static projection")


def direct_answer(rows,pins):
    witness = next((r for r in rows if includes(dict(enumerate(r)),pins)),None)
    return {"status":"impossible"} if witness is None else {"status":"member","row":witness}


def controls(directory):
    k,_,primitive = setup()
    n = json.loads((directory/"native.json").read_bytes())
    queries = json.loads((directory/"probes.json").read_bytes())["results"]
    timing,records = {},{}
    for spec in n["sources"]:
        key = spec["id"]
        rows,work = measure(timing,key+"_primitive",lambda: explicit(k,primitive,spec["field"]))
        ladder = measure(timing,key+"_ladder",lambda: uniform_ladder(rows,len(spec["field"])))
        trials = []
        reference = None
        for _ in range(Q["timing_repetitions"]):
            stage = {}
            result = measure(stage,"lookup",lambda: [direct_answer(rows,p) for p in queries[key]["pins"]])
            if reference is None:
                reference = result
            if result!=reference:
                raise ValueError("Direct partial lookup is not deterministic")
            trials.append(stage)
        records[key] = {"rows":rows,"primitive_work":work,"ladder":ladder,
                        "matches":reference,"lookup_timings":trials}
    dump(directory/"controls.json",{"results":records,"timing":timing})


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm",choices=("learn","probes","controls"))
    ap.add_argument("out",type=Path)
    a = ap.parse_args()
    {"learn":learner,"probes":probes,"controls":controls}[a.arm](a.out)
