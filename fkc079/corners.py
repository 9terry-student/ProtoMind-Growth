"""Illustrations only: two candidate neighbors with identical three roles and opposite outcomes."""
import argparse,json
from collections import defaultdict
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra,X
from fkc077.retrospective.splits import enter
from .future import sealed_bank
from .checks import census
from .source import ROOT,operational
from .run import plan_for


def choose(r):
    edges={(i,j) for i,j,*_ in r["active"]}
    _,_,paths=census(edges);pool=defaultdict(lambda:defaultdict(list))
    terms=r["symbols"]
    def length(role,u):return terms[role][str(u)][2]
    for i,j,_,_,status,q in r["rows"]:
        if status not in ("IDENTITY","DIFFERENT"):continue
        for a,c in paths.get((i,j),()):pool[i,a,c][status].append((length("E",j),j))
    choices=[]
    for (i,a,c),groups in pool.items():
        if len(groups)!=2:continue
        (u,h),(v,k)=map(min,[groups["IDENTITY"],groups["DIFFERENT"]])
        choices.append((length("D",i)+length("E",a)+length("D",c)+u+v,i,a,c,h,k))
    return min(choices) if choices else None


def inspect(p,r):
    s=r["seed"];z=choose(r)
    if z is None:return {"seed":s,"status":"NO_MATCHED_EXAMPLES"}
    cost,i,k,c,j,y=z;terms=r["symbols"]
    def term(role,n):return V.T(terms[role][str(n)][0])
    d,a,g,e,h=term("D",i),term("E",k),term("D",c),term("E",j),term("E",y)
    cp,sha=operational(p,s);world=cp["final_checkpoint"]
    alg=Algebra(p,world,world);need(sha==r["checkpoint"],"different anchors")
    active={(u,v):[t,key] for u,v,t,key,_ in r["active"]}
    rows={(z[0],z[1]):z for z in r["rows"]}
    facts=[]
    for u,v in [(i,k),(c,k),(c,j),(c,y)]:
        val=alg.symbol(enter(term("D",u),term("E",v)))
        need(val==alg.symbol(X),"equivalent support spelling changed")
        facts.append([u,v,active[u,v]])
    def compose(*xs):
        t=X
        for v in reversed(xs):t=enter(v,t)
        return t
    P=compose(a,d);analysis=[]
    for target,v in [(j,e),(y,h)]:
        row=rows[i,target];good=row[4]=="IDENTITY";Q=compose(v,g);R=compose(d,v)
        result=alg.symbol(R);need(result is not None and (result==alg.symbol(X))==good,"wrong combination")
        pq=compose(P,Q,P);qp=compose(Q,P,Q)
        calc=[alg.symbol(t) for t in (P,Q,pq,qp)]
        answer=None
        if None not in calc:
            need((calc[0]==calc[2])==good and (calc[1]==calc[3])==good,"sandwich equivalence")
            answer=[calc[0]==calc[2],calc[1]==calc[3]]
        example=None
        if not good:
            u=row[5][0];res=alg.probe(R,u)
            need(res is not None and res!=alg.values[u] and digest(res)==row[5][2],"lost ground distinction")
            forms=[]
            for w in (P,pq,Q,qp):
                t=compose(w,a);out=None if alg.symbol(t) is None else alg.probe(t,u)
                forms.append(digest(out) if out is not None else None)
            if None not in forms:need(forms[0]!=forms[1] and forms[2]!=forms[3],"lost sandwich distinction")
            example={"tool":u,"input":alg.values[u],"residual":res,"P_PQP_Q_QPQ_on_encoded_input":forms}
        analysis.append({"E_id":target,"forward_identity":good,"residual_form":result,
                         "PQP_eq_P_and_QPQ_eq_Q":answer,"counterexample":example})
    return {"status":"ILLUSTRATIVE_MATCH","seed":s,"bound_state":sha,"node_sum":cost,"D_A_C_E_E2":[i,k,c,j,y],
            "terms":[V.J(x) for x in (d,a,g,e,h)],"forms":[alg.symbol(t) for t in (d,a,g,e,h)],
            "active_support":facts,"observations":analysis,"stats":dict(alg.stats)}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");args=a.parse_args()
    p=plan_for(args.cohort);z=sealed_bank(p)
    records=[inspect(p,r) for r in z["results"]]
    write(ROOT/"results"/(p["cohort"]+"_corners.json"),records)
    for q in records:print(q["seed"],q["status"],q.get("terms"),[t["PQP_eq_P_and_QPQ_eq_Q"] for t in q.get("observations",[])])
