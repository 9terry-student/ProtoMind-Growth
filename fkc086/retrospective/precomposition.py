"""Post hoc: a switch acting by precomposition, outside the registered passive screen."""
from itertools import product
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import X,Algebra
from fkc085.algebra import chain,size
from fkc085.checks import independently_link
from fkc085.retrospective.factor import tup
from fkc086.run import plan_for
from fkc086.source import ROOT,PREVIOUS,operational
from fkc086.future import sealed_bank

Z=("B",0);I=("L",Z);D=("L",("A",Z,Z));VAR=("F",0)
PATTERNS=(("L",("A",VAR,("A",Z,Z))),("L",("A",VAR,("A",Z,I))))


def decode(v):
    need(v[0]=="L" and v[1][0]=="A" and v[1][1]==v[1][2],"missing terminal duplication")
    v=v[1][1];bits=[]
    while v!=Z:
        need(v[0]=="A" and v[1]!=I and v[2] in (v[1],I),"undecodable branch")
        bits.append(int(v[2]==I));v=v[1]
    return tuple(reversed(bits))


def assess():
    p=plan_for("confirmatory");r,=(y for y in sealed_bank(p)["results"] if not y["assessment"]["vote"])
    s=r["seed"];cp,h=operational(p,s);w=cp["final_checkpoint"];a=Algebra(p,w,w)
    z=json.loads((PREVIOUS/"confirmatory_verification.json").read_bytes())
    link,=(q for q in z["lineages"] if q["seed"]==s)
    g=link["future"]["trial"]["network"]
    need(h==r["checkpoint"] and digest(g)==r["earlier_network_digest"] and s==54151 and
         not r["report"]["forms"] and cp["state_digest"]==link["end_state_digest"],"wrong negative history")
    m=a.order[0];need(a.symbol(m)==D,"different marker")
    T=list(map(V.T,g["terms"]));edges={(u,v):k for u,v,k,*_ in g["edges"]};paths=independently_link(edges)
    pools=[[],[]]
    for b,v,n,cat,code,*_ in g["gaps"]:
        if not code:continue
        h=tup(g["forms"][code][0])
        if h not in PATTERNS:continue
        need(cat=="UNRESOLVED" and n==len(paths[b,v]),"not outside screen")
        for i,j in paths[b,v]:pools[PATTERNS.index(h)].append((i,j,b,v))
    tests=[]
    for (i,j,b,v),(u,t,d,y) in product(*pools):
        if (i,j,v)!=(u,t,y) or b==d:continue
        A,U,B,C,W=[T[k] for k in (i,j,b,d,v)]
        keys=[edges[x] for x in ((i,j),(i,v),(b,j),(d,j))]
        need(all(a.symbol(term)==a.symbol(X) for term in (chain(A,U),chain(A,W),chain(B,U),chain(C,U)))
             and (a.symbol(chain(B,W)),a.symbol(chain(C,W)))==PATTERNS,"basis disagreement")
        P=chain(W,A);Q=chain(U,B);R=chain(U,C)
        ids=[a.symbol(q) for q in (P,Q,R)]
        need(None not in ids and len(set(ids))==3 and a.symbol(X) not in ids and
             all(a.symbol(chain(z,z))==form for z,form in zip((P,Q,R),ids)),"need three proper projections")
        choices=(chain(Q,P),chain(R,P));table=[];closed=set()
        for k in range(4):
            for bits in product((0,1),repeat=k):
                t=Z
                for bit in bits:t=("A",t,t if bit==0 else I)
                predicted=("L",("A",t,t))
                term=chain(A,*(choices[c] for c in bits),U,m)
                out=a.symbol(term)
                need(out==predicted and decode(out)==bits and out not in closed,"precomposition conflict")
                closed.add(out);table.append(["".join(map(str,bits)),size(out),digest(out)])
        tests.append({"source_keys":[[k,r["origins"][k]] for k in keys],"indices":[i,j,b,d,v],
                      "maps":[V.J(k) for k in (P,Q,R)],"marker":m,"entry":V.J(chain(U,m)),"words":table})
    need(len(tests)==2,"unexpected illustrative count")
    return {"seed":s,"status":"POST_HOC_ONLY","original_vote":r["assessment"]["vote"],
            "H":PATTERNS,"examples":tests,"checks":dict(a.stats)}


if __name__=="__main__":
    z=assess();f=ROOT/"results"/"posthoc_precomposition.json"
    need(not f.exists(),"duplicate probe");write(f,z)
    for r in z["examples"]:print(r["source_keys"],r["entry"],len(r["words"]))
