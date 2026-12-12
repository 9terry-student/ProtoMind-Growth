"""Exploratory calibration only: a register with promoted names but no primitive letters."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc077.space import X,Algebra
from fkc086.retrospective.initial import apply
from fkc087.source import ROOT,operational
from fkc087.index import read
from fkc087.run import plan_for

a,b,c=[("V",i) for i in range(3)]
I=("L",("B",0))
roles={"turn":(2,(b,a)),"W":(2,((a,b),b)),"G":(2,(b,(a,b))),"B":(3,(a,(b,c))),
       "K":(2,a),"S":(3,((a,c),(b,c))),"I":(1,a)}


def check_tools(alg,cp):
    match={}
    from fkc076.retrospective.bounded_beta import Referee
    def multi(t):
        v=alg.m.normal(t,budget=alg.sl)
        w=Referee(alg.sr).full(L.lower(t,alg.values))
        need(v==w,"different free slots")
        return v
    for role,(arity,target) in roles.items():
        wanted=multi(target)
        for i in range(alg.k):
            t=i
            for x in (a,b,c)[:arity]:t=t,x
            if multi(t)==wanted:match.setdefault(role,i)
    for j,v in enumerate(alg.values[:alg.k]):
        for k,h in (("E_I",I),("E_K",L.K)):
            if v==("L",("A",("B",0),h)):match.setdefault(k,j)
    def Rto(T):
        if type(T) is int:return [("R",T)]
        return [("L",B)]+Rto(T[0])+Rto(T[1])
    B,G,W,EI,EK=[match[z] for z in ("B","G","W","E_I","E_K")]
    eye=(EI,EI);K=(EK,eye);T=((B,G),K);D=((B,B),T)
    C=((B,(T,D)),D);S=((B,(B,W)),((B,C),(B,B)))
    leftK=[("L",B),("L",B)]+Rto((K,eye));turn=leftK+[("L",G)]
    bank={"I":eye,"K":K,"turn":T,"D":D,"C":C,"S":S}
    need(alg.symbol(K)==L.K and alg.symbol(S)==L.S and alg.symbol(eye)==I,"failed reconstruction")
    need(alg.symbol(apply(leftK))==alg.symbol((alg.k,a)) and
         alg.symbol(apply(turn))==alg.symbol((T,a))==("L",("A",("B",0),("F",0))),"register recovery")
    examples=[]
    for x in [eye,K,S,T,D,C]:
        word=turn+Rto(x)
        h=alg.symbol((x,a));ans=alg.symbol(apply(word))
        status="UNKNOWN" if None in (ans,h) else "OK" if h==ans else "FAIL"
        examples.append([len(word),status])
    return {"roles":match,"latest":max(cp["promoted_meta"][i]["period_added"] for i in [B,G,W,EI,EK]),
            "terms":bank,"K_program":leftK,"turn_program":turn,"probes":examples}


def source_laws(keys):
    record={};counts=Counter()
    for key in keys:
        l,r=V.parse_key(key);n=len(V.tvars(l)|V.tvars(r));counts[n]+=1
        if not n or n>3:continue
        perm=(a,b,c)[:n]
        for u,v in [(l,r),(r,l)]:
            h=u
            for x in reversed(perm):
                if not V.is_app(h) or h[1]!=x:break
                h=h[0]
            else:
                if V.tvars(h):continue
                for name,(m,y) in roles.items():
                    if m==n and v==y:record.setdefault(name,[]).append([V.size(h),key])
    return dict(counts),{name:[len(v),sorted(v)[:2]] for name,v in sorted(record.items())}


def inspect(seed):
    p=plan_for("pilot");record=read(p,seed);cp=operational(p,seed)[0]["final_checkpoint"]
    a=Algebra(p,cp,cp);z=check_tools(a,cp)
    counts,observed=source_laws(record["proofs"].keys()|record["extra_observations"].keys())
    return {"seed":seed,"witness":z,"variables":counts,"observable":observed}
