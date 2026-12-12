"""Outside the locked sufficient condition: inspect its one negative P336 history only."""
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import X,Algebra
from fkc085.algebra import chain,signature,size
from fkc085.checks import readout,independently_link
from fkc085.future import sealed_bank
from fkc085.run import plan_for
from fkc085.source import ROOT,operational
from .factor import tup

B0=("B",0)
DELTA=("L",("A",B0,B0))
PRECOMPOSE=("L",("A",("F",0),("A",B0,B0)))


def power(j):
    v=B0
    for _ in range(j+1):v=("A",v,v)
    return ("L",v)


def assess():
    p=plan_for("confirmatory");rows=sealed_bank(p)["results"]
    r,=(q for q in rows if not q["assessment"]["vote"])
    s=r["seed"];g=r["network"];cp,h=operational(p,s)
    need(s==54151 and h==r["checkpoint"] and p["boundary"]==336 and not g["tests"],"wrong negative")
    w=cp["final_checkpoint"];a=Algebra(p,w,w);m=r["probe"]
    need(a.symbol(m)==DELTA and m==a.order[0],"not a natural probe")
    edges={(i,j):k for i,j,k,*_ in g["edges"]};paths=independently_link(edges);T=list(map(V.T,g["terms"]))
    words=[""]+[q[:n] for n in range(1,6) for q in ("PQPQP","QPQPQ")];cases=[]
    for b,v,n,cat,code,*_ in g["gaps"]:
        if code is None or tup(g["forms"][code][0])!=PRECOMPOSE:continue
        need(cat=="UNRESOLVED" and n==len(paths[b,v]),"not outside the registered class")
        for i,j in paths[b,v]:
            A,U,D,W=(T[t] for t in (i,j,b,v));P=chain(W,A);Q=chain(U,D);H=chain(D,W)
            keys=[edges[i,j],edges[i,v],edges[b,j]]
            need(all(a.symbol(t)==a.symbol(X) for t in (chain(A,U),chain(A,W),chain(D,U))) and
                 a.symbol(H)==PRECOMPOSE and all(a.symbol(chain(t,t))==a.symbol(t) and
                 a.symbol(t) not in (None,a.symbol(X)) for t in (P,Q)),"unsupported projection")
            table=[];modes={"P":P,"Q":Q}
            for word in words:
                z=readout(word);need(z==signature(word),"decode")
                values=[]
                for (outside,inside),q in zip(((A,U),(D,U),(A,W)),z,strict=True):
                    term=chain(outside,*(modes[c] for c in word),inside,m)
                    observed=a.symbol(term)
                    need(observed==power(q) and size(observed)==2**(q+2),"tree prediction")
                    values.append(digest(observed))
                table.append([word,z,values])
            need(len({tuple(x[2]) for x in table})==len(words),"word collision")
            cases.append({"indices":[i,j,b,v],"source":[[k,r["origins"][k]] for k in keys],
                          "P":V.J(P),"Q":V.J(Q),"tests":table,"inputs":[V.J(chain(t,m)) for t in (U,W)]})
    need(len(cases)==2,"unrecorded example")
    return {"seed":s,"probe":m,"normal":DELTA,"H":PRECOMPOSE,"classification":"UNRESOLVED",
            "status":"POST_HOC_ONLY","unchanged_registered_vote":r["assessment"]["vote"],"cases":cases,
            "model_check":dict(a.stats)}


if __name__=="__main__":
    out=ROOT/"results"/"posthoc_54151_precomposition.json";need(not out.exists(),"already recorded")
    z=assess();write(out,z)
    for t in z["cases"]:print(t["source"],t["inputs"],len(t["tests"]))
