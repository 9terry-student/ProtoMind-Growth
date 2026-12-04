"""Learner-only qualification of counterexample and finite-closure opportunity."""
import argparse
from collections import Counter
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc006.observations import restore
from fkc013.properties import evaluate
from fkc013.source import generate

from .closure import native_closure
from .source import WORLD, clauses, histories


def results(predicates, ops, k, primitives, obligations):
    observed = evaluate(k,primitives,predicates,ops)
    trials = {}
    for sym in ops:
        cases=[]
        for i,r in enumerate(obligations):
            if all((sym in observed[p]) == sign for p,sign in r["premises"]):
                p,sign = r["consequent"]
                cases.append((i, (sym in observed[p]) == sign))
        trials[sym] = cases
    return trials


def pilot():
    k,prims = make_prims(WORLD)
    start=process_time_ns()
    candidate = native_closure(k,prims,3,10000)
    closure_cpu=process_time_ns()-start
    rows=[]
    for i,p,learned,inference in histories():
        clauses_i = clauses(inference)
        predicates=learned["predicates"]["RECOVER"]
        old={int(s):x for s,x in learned["ops"].items() if x["arity"] == 3}
        inventory={x["orbit"] for x in old.values()}
        agent=restore(WORLD,p,1510000+i,{"arity":4,"window":640})
        start=process_time_ns()
        variants=generate(agent,3,16000,9,inventory)
        ops=dict(enumerate(variants))
        counter=results(predicates,ops,k,prims,clauses_i)
        failure=Counter(p for rows in counter.values() for p,valid in rows if not valid)
        rows.append({"seed_id":i,"premises":len(clauses_i),"new_orbits":len(variants),
                     "witnessed_failures":len(failure),"fresh_generator_cpu_ns":process_time_ns()-start})
    return {"closure_stable":candidate["stable"],"closure_counts":candidate["counts"],
            "essential":sum(x["essential"] for x in candidate["operators"]),
            "orbit_count":len({x["orbit"] for x in candidate["operators"]}),
            "closure_cpu_ns":closure_cpu,"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    dump(args.out,pilot())
