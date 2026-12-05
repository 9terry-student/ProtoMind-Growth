"""Freeze native induction and symbolic answers before independent controls."""
import argparse
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.run import setup
from fkc018.theory import members,source_types
from fkc022.learn import discover,oriented
from fkc023.learn import induce

from .completion import learn,serial
from .source import P,extensional,generative
from .theory import challenges,compare


def edge_relation(k,primitive,law):
    bounds = law["bounds"]
    active = [i for i,(lo,hi) in enumerate(bounds) if lo!=hi]
    low = {a[0] for a in bounds}
    if len(low)!=1:
        raise ValueError("No common low value for head-output comparison")
    h = oriented(k,primitive,law["side"])
    rows = {(x,y) for x,y in product(active,repeat=2) if h[x*k+y]==bounds[x][1]}
    m,extra = learn(rows,2)
    if extra is not None or any(d is None for d in m.defaults):
        raise ValueError("No exact default-completion certificate for the edge relation")
    require = all(m.domains[i]==set(active) for i in (0,1))
    if not require:
        raise ValueError("The edge projections restrict isolated active witnesses")
    return {"side":law["side"],"active":active,"bottom":min(low),
            "rows":sorted(rows),"completion":serial(m,extra)}


def from_scratch(k,primitive):
    before = discover(k,primitive)
    after = [induce(k,primitive,action) for action in before]
    return next(a for a in after if a["status"]=="certified_conjunction")


def from_relations(k,native):
    grid = list(product(range(k),repeat=4))
    sets = source_types(k,4,native)
    forms = []
    for m in sets:
        rows = {grid[i] for i in members(m)}
        observed,extra = learn(rows,4)
        forms.append({"type":format(m,"x"),"rows":len(rows),"result":serial(observed,extra)})
    return forms


def repeat(job):
    baseline = None
    timings = []
    for _ in range(P["repetitions"]):
        outcome,t = job()
        if baseline is None:
            baseline = outcome
        if baseline!=outcome:
            raise ValueError("Experimental deterministic replay disagrees")
        timings.append(t)
    return {"raw":baseline,"timings":timings}


def native(out):
    t = {}
    k,_,primitive = setup()
    gen = measure(t,"authenticate_generative",generative)
    inherited = next(x for x in gen["prior"] if x["status"]=="certified_conjunction")
    history = measure(t,"edge_completion_inheritance",lambda: edge_relation(k,primitive,inherited))
    cold = measure(t,"primitive_structural_reconstruction",lambda: from_scratch(k,primitive))
    reconstructed = measure(t,"edge_completion_from_reconstruction",lambda: edge_relation(k,primitive,cold))
    if history!=reconstructed:
        raise ValueError("The cold compiler produced different knowledge")
    empty = measure(t,"projection_only",lambda: discover(k,primitive,empty=True))
    ext = measure(t,"authenticate_extensional",extensional)
    other = measure(t,"extensional_completion_induction",lambda: from_relations(k,ext))
    work = {}
    for rank,rand in zip(P["ranks"],P["seeds"],strict=True):
        pairs = measure(t,f"generate_rank{rank}",lambda: challenges(rank,rand,history["side"]))

        def branch():
            paid = {}
            results = measure(paid,"theory_comparison",lambda: [
                compare(q,rank,k,history) for q in pairs])
            return results,paid

        work[str(rank)] = {"pairs":pairs,"comparison":repeat(branch)}
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"native.json",{"model":history,"reconstructed":reconstructed,"projection_only":empty,
                            "extensional":other,"scopes":work,"timing":t,
                            "environment":{"python":platform.python_version(),"platform":platform.platform(),
                                           "numpy":np.__version__}})


def tables(term,grid,primitive,k):
    if isinstance(term,int):
        return grid[term]
    _,a,b = term
    return primitive[k*tables(a,grid,primitive,k)+tables(b,grid,primitive,k)]


def controls(out):
    k,_,primitive = setup()
    record = json.loads((out/"native.json").read_bytes())
    reports = {}
    for rank in P["ranks"]:
        pairs = record["scopes"][str(rank)]["pairs"]
        clock = {}
        grid = measure(clock,"valuation_grid",lambda: np.indices((k,)*rank,dtype=np.intp).reshape(rank,-1))
        bottom = record["model"]["bottom"]

        def direct():
            t = {}

            def assess():
                rows = []
                for p in pairs:
                    a = tables(p["left"],grid,primitive,k)
                    b = tables(p["right"],grid,primitive,k)
                    x,y = a!=bottom,b!=bottom
                    rows.append({"left_implies_right":bool(np.all(~x|y)),
                                 "right_implies_left":bool(np.all(~y|x)),
                                 "equal":bool(np.array_equal(a,b)),
                                 "support_sizes":[int(x.sum()),int(y.sum())]})
                return rows

            return measure(t,"exact_table_comparison",assess),t

        reports[str(rank)] = {"setup":clock,"comparison":repeat(direct)}
    dump(out/"controls.json",reports)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm",choices=("learn","controls"))
    ap.add_argument("out",type=Path)
    a = ap.parse_args()
    {"learn":native,"controls":controls}[a.arm](a.out)
