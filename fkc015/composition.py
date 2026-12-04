"""Compose scoped conclusions by using certified replacements for failed premises."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.headroom import primitive_ops

from .readout import flags, obligation_table, same
from .source import PHASE, WORLD, clauses, histories


REG = PHASE / "registry/D1_CERTIFIED_COMPOSITION.json"


def key(r):
    return tuple(tuple(x) for x in r["premises"]),tuple(r["consequent"])


def construct(model, raw):
    """Use the native premise certificates, without checking any conclusion."""
    started=process_time_ns()
    claims=clauses(model)
    repaired={q["premise_id"]:i for i,q in enumerate(raw["repairs"]["revisions"])}
    ids={key(r):i for i,r in enumerate(claims)}
    ops=raw["universe"]["operators"]
    candidates={}
    for scope,b in raw["scopes"].items():
        def qualified(report):
            return not report["counter"] and len({ops[j]["orbit"] for j in report["positive"]})>=2
        chosen={}
        for i,r in enumerate(claims):
            if qualified(b["prior"][i]):
                chosen[i]=("prior",i,r)
            elif i in repaired:
                j=repaired[i]
                if qualified(b["revised"][j]):
                    chosen[i]=("revised",j,raw["repairs"]["revisions"][j])
        proofs=[]
        for index,chain in enumerate(model["chains"]):
            a=ids[key(model["binary"][chain["binary_rule"]])]
            b=ids[key(model["unary"][chain["unary_rule"]])]
            if a not in chosen or b not in chosen:
                continue
            u,i,left=chosen[a]
            v,j,right=chosen[b]
            if u==v=="prior":
                continue
            midpoint=tuple(left["consequent"])
            if midpoint not in tuple(map(tuple,right["premises"])):
                raise ValueError("Mismatched middle proposition")
            antecedent=set(map(tuple,left["premises"]))
            antecedent.update(tuple(x) for x in right["premises"] if tuple(x)!=midpoint)
            proofs.append({"prior_chain":index,"left":[u,i],"right":[v,j],
                           "premises":sorted(antecedent),"consequent":right["consequent"]})
        candidates[scope]=proofs
    return candidates, process_time_ns()-started


def validate(proofs, model, raw, atoms):
    start=process_time_ns()
    k,prims=make_prims(WORLD)
    base=primitive_ops(prims)
    u=dict(enumerate(raw["universe"]["operators"]))
    vals={j:flags(k,base,atoms,d) for j,d in u.items()}
    claims={"prior":clauses(model),"revised":raw["repairs"]["revisions"]}
    known={d["orbit"] for d in raw["repairs"]["training"].values()}
    counts={}
    for scope,statements in proofs.items():
        tables=u if scope=="all" else {j:d for j,d in u.items() if d["essential"]}
        checks=[]
        for s in statements:
            L=claims[s["left"][0]][s["left"][1]]
            R=claims[s["right"][0]][s["right"][1]]
            mid=tuple(L["consequent"])
            if mid not in tuple(map(tuple,R["premises"])):
                raise ValueError("The proof has no shared middle proposition")
            expected=set(map(tuple,L["premises"])) | (set(map(tuple,R["premises"]))-{mid})
            if sorted(expected)!=s["premises"] or tuple(R["consequent"])!=tuple(s["consequent"]):
                raise ValueError("Composition changed a premise")
            for r in (L,R):
                if not obligation_table(r,tables,vals,known)["certified"]:
                    raise ValueError("Input premise is not certified on the common scope")
            old=obligation_table(model["chains"][s["prior_chain"]],tables,vals,known)
            new=obligation_table(s,tables,vals,known)
            if new["counter"]:
                raise ValueError("A composed proof contradicted its certified premises")
            checks.append(dict(s,exact_result=new,prior_counterexamples=old["counter"]))
        counts[scope]={"compositions":checks,
                       "certified_nonvacuous":sum(x["exact_result"]["certified"] for x in checks),
                       "repaired_previously_refuted":sum(x["exact_result"]["certified"] and
                                                          bool(x["prior_counterexamples"]) for x in checks),
                       "with_novel_essential_support":sum(x["exact_result"]["certified"] and
                           x["exact_result"]["outside_observed_essential_orbits"]>0 for x in checks)}
    return counts,process_time_ns()-start


def run(enrolled):
    cfg=json.loads(REG.read_bytes())
    data=enrolled.read_bytes()
    if sha256(data).hexdigest()!=cfg["e2_archive_sha256"]:
        raise ValueError("Wrong native E2 input")
    with ZipFile(BytesIO(data)) as z:
        store=json.loads(z.read("e2.json"))["rows"]
    results=[]
    for i,_,learned,model in histories():
        proofs,cost=construct(model,store[i])
        outcome,checking=validate(proofs,model,store[i],learned["predicates"]["RECOVER"])
        results.append({"seed_id":i,"scopes":outcome,"composition_cpu_ns":cost,
                        "assessment_cpu_ns":checking})
    return {"seeds":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("e2",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    dump(a.out,run(a.e2))
