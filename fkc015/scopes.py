"""Autonomous repairs from probe failures, then finite closure and native certificates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc013.properties import evaluate

from .closure import native_closure
from .source import E2, WORLD, clauses, histories


def apply(rule,x,truth):
    trigger = all((x in truth[j])==pol for j,pol in rule["premises"])
    j,pol=rule["consequent"]
    return trigger,(x in truth[j])==pol


def repair(k, primitives, predicates, stock, probes, claims, cfg):
    new = {len(stock)+j+100:p["operator"] for j,p in enumerate(probes)}
    sample = stock | new
    observed = evaluate(k,primitives,predicates,sample)
    proposals=[]
    for i,r in enumerate(claims):
        positive,negative=set(),set()
        for j in sample:
            before,after=apply(r,j,observed)
            if before:
                (positive if after else negative).add(j)
        if not negative:
            continue
        candidates=[]
        for j,f in enumerate(predicates):
            if f["arity"] != cfg["role_arity"] or j==r["consequent"][0] or any(
                    a==j for a,_ in r["premises"]):
                continue
            for sign in (True,False):
                # Never turn the conclusion's observed truth column into its own guard.
                target,value=r["consequent"]
                if all(((p in observed[j])==sign)==((p in observed[target])==value) for p in sample):
                    continue
                covered={p for p in positive if (p in observed[j])==sign}
                initial={sample[p]["orbit"] for p in covered if p in stock}
                addition={sample[p]["orbit"] for p in covered if p in new}
                if (len(initial)<cfg["minimum_stock"] or not addition or
                        any((p in observed[j])==sign for p in negative)):
                    continue
                candidates.append(((-len(initial),-len(addition),f["variables"],j,not sign),
                                   (j,sign),sorted(covered),sorted(negative)))
        if candidates:
            _,guard,yes,no=min(candidates)
            proposals.append({"premise_id":i,"guard":guard,
                              "premises":r["premises"]+(guard,),"consequent":r["consequent"],
                              "positive_witnesses":yes,"excluded_failures":no})
    return {"training":sample,"revisions":proposals}


def native_scope(rule, universe, truth):
    supports,counter=[],[]
    for s,o in universe.items():
        before,after=apply(rule,s,truth)
        if before:
            (supports if after else counter).append(s)
    return {"positive":supports,"counter":counter}


def study(i,raw,model,e1,cfg):
    k,prim=make_prims(WORLD)
    source={int(j):o for j,o in raw["ops"].items() if o["arity"] == cfg["role_arity"]}
    predicates=raw["predicates"]["RECOVER"]
    plans=clauses(model)
    started=process_time_ns()
    lower=repair(k,prim,predicates,source,e1["arms"]["FLAT"]["probes"],plans,cfg)
    # Freeze learner-proposed repairs before the exhaustive operator construction.
    repaired=process_time_ns()
    universe=native_closure(k,prim,cfg["role_arity"],cfg["closure_limit"])
    complete=process_time_ns()
    if not universe["stable"]:
        return {"seed_id":i,"repairs":lower,"universe":universe,"incomplete":True}
    active=dict(enumerate(universe["operators"]))
    truth=evaluate(k,prim,predicates,active)
    essential={j:d for j,d in active.items() if d["essential"]}
    scopes={}
    for label,restrict in (("all",active),("essential",essential)):
        scopes[label]={
            "prior":[native_scope(r,restrict,truth) for r in plans],
            "revised":[native_scope(r,restrict,truth) for r in lower["revisions"]],
        }
    end=process_time_ns()
    return {"seed_id":i,"repairs":lower,"universe":universe,"scopes":scopes,
            "repair_cpu_ns":repaired-started,"closure_cpu_ns":complete-repaired,
            "scope_check_cpu_ns":end-complete}


def run(raw,cfg):
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(study,i,d,m,raw["rows"][i],cfg) for i,_,d,m in histories()]
        return {"rows":[j.result() for j in jobs]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("e1",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    dump(args.out,run(json.loads(args.e1.read_bytes()),json.loads(E2.read_bytes())["learning"]))
