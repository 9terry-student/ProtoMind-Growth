"""Detached mathematical control on the actual old vocabulary: which words can play each role?"""
from itertools import product
from fkc053.verify import need
from fkc053 import lambda_check as L
from fkc058.run import write
from fkc077.space import Algebra
from fkc081.access import Assay
from fkc082.future import sealed_bank
from fkc082.run import plan_for
from fkc082.source import ROOT,operational
from .consumer import match
from fkc045 import verify as V

ROLES={"projection":L.K,"identity":("L",("B",0)),
       "flip":("L",("L",("A",("B",0),("B",1)))),
       "consumer":("L",("L",("A",("B",1),("L",("B",1)))))}


def assess(p,r):
    s=r["seed"];cp,h=operational(p,s);a=cp["final_checkpoint"]
    need(r["checkpoint"]==h,"different old state")
    m=Assay(r,a,Algebra(p,a,a));n=len(r["tool_eids"])
    terms=list(range(n))+list(product(range(n),repeat=2))
    known={};unknown=[];roles={k:{"named":[],"pair":[]} for k in ROLES}
    for t in terms:
        result=m.form(t)
        if result is None:unknown.append(V.J(t));continue
        known[t]=result
        for k,u in ROLES.items():
            if result==u:roles[k]["named" if type(t) is int else "pair"].append(V.J(t))
    rows=[]
    for k in r["online"]:
        result=match(k)
        if result is None:continue
        A,D=result
        need(m.valid(k),"invalid recorded equality")
        rows.append({"law":k,"ingredient":V.J(A),"consumer":V.J(D),"A_is_projection":m.form(A)==L.K,
                     "D_is_consumer":m.form(D)==ROLES["consumer"]})
    return {"seed":s,"old_vocabulary":n,"names_and_pairs":len(terms),"resolved":len(known),
            "unresolved":unknown,"roles":roles,"recognized_laws":rows}


if __name__=="__main__":
    p=plan_for("confirmatory");out=[]
    for r in sealed_bank(p)["results"]:
        z=assess(p,r);out.append(z)
        print(z["seed"],len(z["unresolved"]),[(k,x["named"],len(x["pair"])) for k,x in z["roles"].items()],
              len(z["recognized_laws"]),sum(v["A_is_projection"] and v["D_is_consumer"] for v in z["recognized_laws"]),flush=True)
    write(ROOT/"retrospective/vocabulary.json",out)
