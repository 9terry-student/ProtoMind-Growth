"""Independent challenge, repair and finite closure verification."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.headroom import primitive_ops
from fkc007.readout import vector_oracle

from .source import E2, WORLD, clauses, histories


def inputs(k,m):
    return list(product(range(k),repeat=m))


def orbit_code(k,m,table):
    envs = inputs(k,m)
    lookup = dict(zip(envs,table,strict=True))
    return min(bytes(lookup[tuple(a[i] for i in perm)] for a in envs)
               for perm in permutations(range(m))).hex()


def all_essential(k,m,table):
    envs=inputs(k,m)
    for j in range(m):
        grouped={}
        for a,v in zip(envs,table,strict=True):
            key=a[:j]+a[j+1:]
            grouped.setdefault(key,set()).add(v)
        if all(len(value)==1 for value in grouped.values()):
            return False
    return True


def scalar_closure(k,prim,arity,limit):
    """Independent pointwise reference: a minimal closed set containing projections."""
    tuples=inputs(k,arity)
    space={tuple(t[j] for t in tuples) for j in range(arity)}
    steps=[len(space)]
    tables=[(r,np.asarray(v,dtype=np.uint8).ravel().tolist()) for r,v in prim]
    def scalar_apply(operator,values):
        index=0
        for a in values:
            index=index*k+a
        return operator[index]
    while True:
        source=sorted(space)
        output=set(source)
        for r,t in tables:
            for vector_tuple in product(source,repeat=r):
                output.add(tuple(scalar_apply(t,_values) for _values in zip(*vector_tuple))
                           if r else (t[0],)*len(tuples))
        steps.append(len(output))
        if len(output)>limit:
            raise ValueError("Independent closure exceeded the prospective ceiling")
        if space==output:
            return space,steps
        space=output


def flags(k,prim,atoms,operator):
    bits={}
    for i,a in enumerate(atoms):
        if a["arity"]!=operator["arity"]:
            continue
        exact=vector_oracle(k,a["variables"],prim+[(operator["arity"],operator["table"])])
        l,r=a["equation"]
        bits[i]=bool(np.array_equal(exact(l),exact(r)))
    return bits


def applies(r, f):
    ahead=all(f[j]==pol for j,pol in r["premises"])
    j,pol=r["consequent"]
    return ahead,f[j]==pol


def same(a,b):
    return json.loads(json.dumps(a))==b


def claims_readout(report, plans, k, prims, atoms, old):
    complete = prims + [(d["arity"],d["table"]) for j,d in sorted(old.items()) if j>=len(prims)]
    arity=3
    exact=vector_oracle(k,arity,complete)
    tested={}
    for name,r in report["arms"].items():
        existed={d["orbit"] for d in old.values() if d["arity"] == arity}
        failed,ess=set(),set()
        orbits=set()
        checks=0
        cases_by_type=Counter()
        for probe in r["probes"]:
            d=probe["operator"]
            if exact(d["body"]).tolist()!=d["table"] or orbit_code(k,arity,d["table"])!=d["orbit"]:
                raise ValueError("Invalid autonomous operator construction")
            if d["orbit"] in existed:
                raise ValueError("A previously tested orbit was counted again")
            if all_essential(k,arity,d["table"])!=d["essential"]:
                raise ValueError("Incorrect support classification")
            existed.add(d["orbit"])
            orbits.add(d["orbit"])
            bits=flags(k,prims,atoms,d)
            expected=[(j,b) for j,o in enumerate(plans) for a,b in [applies(o,bits)] if a]
            if not same(expected,probe["cases"]):
                raise ValueError("Incorrect native premise verdicts")
            checks+=len(expected)
            for j,v in expected:
                if not v:
                    failed.add(j)
                    cases_by_type["essential" if d["essential"] else "inessential"]+=1
                    if d["essential"]:
                        ess.add(j)
        if checks!=r["checks"]:
            raise ValueError("Incomplete paid premise count")
        for draw,q in r["milestones"].items():
            selected=[s for s in r["probes"] if s["draw"]<=int(draw)]
            ff={i for s in selected for i,y in s["cases"] if not y}
            ee={i for s in selected if s["operator"]["essential"] for i,y in s["cases"] if not y}
            if q!={"orbits":len(selected),"failures":len(ff),"essential_failures":len(ee)}:
                raise ValueError("Fixed-draw checkpoint disagrees with probe sequence")
        tested[name]={"verified_new_orbits":len(orbits),"checked_instances":checks,
                      "falsified_premises":len(failed),"essential_falsified_premises":len(ess),
                      "exact_counterexamples_by_type":dict(cases_by_type),
                      "draws":r["draws"],"actual_cpu_ns":r["actual_cpu_ns"],"milestones":r["milestones"]}
    win=tested["GUIDED"]["essential_falsified_premises"]>max(
        tested[n]["essential_falsified_premises"] for n in ("FLAT","MUTATE"))
    return tested,win


def obligation_table(rule, universe, vals, observed):
    hits,failed=[],[]
    for j in universe:
        a,b=applies(rule,vals[j])
        if a:
            (hits if b else failed).append(j)
    support={universe[j]["orbit"] for j in hits}
    outside={universe[j]["orbit"] for j in hits
             if universe[j].get("essential",False) and universe[j]["orbit"] not in observed}
    return {"positive":hits,"counter":failed,"support_orbits":len(support),
            "outside_observed_essential_orbits":len(outside),
            "certified":len(support)>=2 and not failed}


def scope_readout(out, plans, probes, k, prims, atoms, old,cfg):
    arity=cfg["role_arity"]
    target=out["universe"]
    if not target["stable"]:
        raise ValueError("No fixed point to certify")
    truth,steps=scalar_closure(k,prims,arity,cfg["closure_limit"])
    if steps!=target["counts"]:
        raise ValueError("The closure layers do not agree")
    universe=dict(enumerate(target["operators"]))
    if len(universe)!=len(truth) or {tuple(x["table"]) for x in universe.values()}!=truth:
        raise ValueError("Native and independent universes differ")
    exact=vector_oracle(k,arity,prims)
    closure_flags={}
    for j,d in universe.items():
        if (exact(d["body"]).tolist()!=d["table"] or orbit_code(k,arity,d["table"])!=d["orbit"]
                or all_essential(k,arity,d["table"])!=d["essential"]):
            raise ValueError("An exhaustive table lacks a primitive witness")
        closure_flags[j]=flags(k,prims,atoms,d)
    stock={j:x for j,x in old.items() if x["arity"]==arity}
    if any(tuple(x["table"]) not in truth for x in stock.values()):
        raise ValueError("Observed stock lies outside the known primitive closure")
    sample=stock | {len(stock)+100+j:r["operator"] for j,r in enumerate(probes["arms"]["FLAT"]["probes"])}
    if not same(sample,out["repairs"]["training"]):
        raise ValueError("Scope repair accessed a different evidence set")
    if any(tuple(x["table"]) not in truth for x in sample.values()):
        raise ValueError("An autonomous probe lies outside the primitive closure")
    flag={j:flags(k,prims,atoms,x) for j,x in sample.items()}
    revised=out["repairs"]["revisions"]
    covered=set()
    for r in revised:
        i=r["premise_id"]
        old_rule=plans[i]
        expected=dict(premises=r["premises"],consequent=r["consequent"])
        if i in covered or not same(old_rule["premises"]+(tuple(r["guard"]),),r["premises"]):
            raise ValueError("Invalid repair provenance")
        covered.add(i)
        before = obligation_table(old_rule,sample,flag,set())
        after = obligation_table(expected,sample,flag,set())
        known={sample[j]["orbit"] for j in after["positive"] if j in stock}
        novel={sample[j]["orbit"] for j in after["positive"] if j not in stock}
        if (len(known)<cfg["minimum_stock"] or not novel or after["counter"]
                or not before["counter"] or after["positive"]!=r["positive_witnesses"]
                or before["counter"]!=r["excluded_failures"] or list(old_rule["consequent"])!=r["consequent"]):
            raise ValueError("A learned repair used invalid evidence")
        j,pol=r["guard"]
        q,value=r["consequent"]
        if j==q or all((f[j]==pol)==(f[q]==value) for f in flag.values()):
            raise ValueError("Repair is a proxy for its conclusion on the evidence")
    observed={o["orbit"] for o in sample.values()}
    reports={}
    for mode,l in (("all",universe),("essential",{j:d for j,d in universe.items() if d["essential"]})):
        pair={}
        for group,rules in (("prior",plans),("revised",revised)):
            scores=[]
            for j,o in enumerate(rules):
                row=obligation_table(o,l,closure_flags,observed)
                old_native=out["scopes"][mode][group][j]
                if any(row[k]!=old_native[k] for k in ("positive","counter")):
                    raise ValueError("A scoped statement failed independent checking")
                scores.append(row)
            pair[group]={"certified":sum(x["certified"] for x in scores),
                         "refuted":sum(bool(x["counter"]) for x in scores),
                         "certified_with_novel_essential_support":sum(x["certified"] and
                             x["outside_observed_essential_orbits"]>0 for x in scores),
                         "cases":scores}
        reports[mode]=pair
    return {"closure_layers":steps,"table_count":len(truth),
            "essential_tables":sum(d["essential"] for d in universe.values()),
            "orbits":len({d["orbit"] for d in universe.values()}),
            "repairs":len(revised),"truth_by_scope":reports,
            "costs_ns":{k:v for k,v in out.items() if k.endswith("_cpu_ns")}}


def assess(i,learned,model,a,b,cfg):
    start=process_time_ns()
    if a["seed_id"]!=i or b["seed_id"]!=i:
        raise ValueError("Incorrect FKC-015 lineage")
    k,prims=make_prims(WORLD)
    base=primitive_ops(prims)
    atoms=learned["predicates"]["RECOVER"]
    old={int(s):d for s,d in learned["ops"].items()}
    plans=clauses(model)
    if not same(plans,a["premises"]):
        raise ValueError("Used different premise claims")
    outcomes,passed=claims_readout(a,plans,k,base,atoms,old)
    scope=scope_readout(b,plans,a,k,base,atoms,old,cfg)
    return {"seed_id":i,"premises":len(plans),"probe_arms":outcomes,"guided_win":passed,
            "scope":scope,"assessment_cpu_ns":process_time_ns()-start}


def readout(a,b):
    cfg=json.loads(E2.read_bytes())["learning"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(assess,i,r,m,a["rows"][i],b["rows"][i],cfg) for i,_,r,m in histories()]
        out=[j.result() for j in jobs]
    return {"seeds":out,"guided_signal":sum(r["guided_win"] for r in out)>=2}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("e1",type=Path)
    p.add_argument("e2",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    dump(a.out,readout(json.loads(a.e1.read_bytes()),json.loads(a.e2.read_bytes())))
