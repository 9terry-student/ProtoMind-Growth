"""Post hoc P300 calibration only: what can the earliest promoted actions express?"""
from itertools import product
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import X,Algebra
from fkc086.run import plan_for
from fkc086.source import ROOT,operational
from fkc086.index import read

FLIP=("L",("A",("B",0),("F",0)))


def apply(word):
    q=X
    for op,m in word:
        need(op in ("L","R"),"unknown letter")
        q=(m,q) if op=="L" else (q,m)
    return q


def primitive(alg,t):
    """Use the literal raw identifier DAG, not the result of normalizing the desired word."""
    def expand(n):
        if n<2:return alg.k+n
        l,r=alg.m.graph[n]
        need(0<=l<n and 0<=r<n,"nonancestral tool")
        return expand(l),expand(r)
    if type(t) is int:return expand(alg.ids[t])
    if V.is_var(t):return X
    return primitive(alg,t[0]),primitive(alg,t[1])


def bracket(t,K,S):
    if t==X:return ((S,K),K)
    if not V.tvars(t):return K,t
    a,b=t
    if b==X and not V.tvars(a):return a
    return ((S,bracket(a,K,S)),bracket(b,K,S))


def right(t,K,S):
    if type(t) is int:
        need(t in (K,S),"not pure")
        return [("R",t)]
    return [("L",K),("L",S)]+right(t[0],K,S)+right(t[1],K,S)


def seed_evidence(a,before):
    K=a.k;S=K+1;meta=before["promoted_meta"]
    need(len(meta)==a.k and all(x["tool_idx"]==i and x["eid"]==a.ids[i] and
         x["verify_status"]=="PROVED" and 0<before["id_period"][x["eid"]]<=x["period_added"] for i,x in enumerate(meta)),"promotion clock")
    first=[q for q in meta if q["period_added"]==1];names=[K,S]+[q["tool_idx"] for q in first]
    letters=list(product(("L","R"),names));matches=[];rows=Counter()
    for n in range(3):
        for word in product(letters,repeat=n):
            h=a.symbol(apply(word))
            if h is None:rows["unknown"]+=1;continue
            rows["checked"]+=1
            if h==FLIP:matches.append(word)
    return {"p1":first,"names":names,"counts":dict(rows),"matches":matches}


def explore():
    p=plan_for("pilot");need(p["boundary"]==300,"different exploration")
    rows=[]
    for s in p["seeds"]:
        cp,h=operational(p,s);w=cp["final_checkpoint"];a=Algebra(p,w,w)
        rec=seed_evidence(a,w);id0=rec["matches"][0];K=a.k;S=K+1
        prior=read(p,s)["proofs"]
        k="(0,(2,v0))==(2,v0)"
        need(k in prior and prior[k][0]==4 and a.symbol((2,(K,X)))==FLIP,"early example")
        checks=[]
        for target in [(X,X), (2,X), (X,(4,X)), ((X,0),X)]:
            raw=primitive(a,target);program=bracket(raw,K,S);word=list(id0)+right(program,K,S)
            result=a.symbol(target);compiled=a.symbol(apply(word))
            if None in (compiled,result):status="UNKNOWN"
            else:need(compiled==result,"failed encoding");status="VERIFIED"
            checks.append({"target":V.J(target),"raw":V.J(raw),"closed":V.J(program),"word":word,"status":status})
        rows.append({"seed":s,"checkpoint":h,"first":rec,"early_equation":[k,prior[k]],"tests":checks})
    return rows


if __name__=="__main__":
    z=explore();file=ROOT/"results"/"posthoc_p300_initial.json"
    need(not file.exists(),"existing exploratory result")
    write(file,z)
    for x in z:
        print(x["seed"],x["first"]["names"],x["first"]["counts"],x["first"]["matches"][:4],
              [(q["status"],len(q["word"])) for q in x["tests"]])
