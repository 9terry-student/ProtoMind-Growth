"""Calibration only. Count unresolved control terms against a potential bound, never as successes."""
from fkc090.source import ROOT,operational,receipt,member
from fkc090.run import plan_for
from fkc053 import lambda_check as L
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc089.judge import meaning
from fkc089.decoder import compact
from collections import Counter
from functools import lru_cache
from zipfile import ZipFile
from time import process_time
from itertools import product
import json

H=5
@lru_cache(None)
def value(t):
    try:return Referee(4500).full(t)
    except (Censored,RecursionError):return None

def pool(names):
    bags={1:[Counter((L.K,L.S)),Counter(names)]};r={};unc=set()
    for n in range(2,H+1):
        small=[Counter(),Counter()]
        for left in range(1,n):
            for i,j in ((0,0),(0,1),(1,0)):
                for (a,ac),(b,bc) in product(bags[left][i].items(),bags[n-left][j].items()):
                    t=("A",a,b);v=value(t)
                    if v is None:unc.add(t);v=t
                    small[i+j][v]+=ac*bc
        bags[n]=small
    union=set().union(*(set(c) for pair in bags.values() for c in pair))
    print("syntax",[(a.total(),b.total(),len(set(b)&unc)) for a,b in bags.values()],"residuals",len(unc),"resolved",len(union-unc))
    return union-unc,unc

def record(seed):
    cp=operational(plan_for("pilot"),seed)[0]["final_checkpoint"];ids=cp["online_law_snapshot"]["tool_eids"]
    f,r,_=receipt("pilot",seed)
    with ZipFile(f) as fh:t=member(fh,r,f"{seed}/shared-P316.trace.json.gz")[0]
    log=t["law_provenance"];periods=log["periods"];b=min(p["app"][0] for p in periods.values());prior=min(p["bank"][0] for p in periods.values())
    library=set(L.tool_terms(cp,ids));one,uns=pool(library)
    fresh={j:meaning(k) for j,k in enumerate(cp["id_key"]) if j>=prior}
    times={q:int(t) for t,x in periods.items() for q in range(*x["app"])};later={ith for q,(a,d,e) in enumerate(cp["app_cache"]) if q>=b and e is not None for ith in (a,d) if ith>=prior and cp["id_period"][ith]<times[q]}
    forms={i:(1,str(i)) for i in [0,1,*ids]};bound=Counter();ex=[]
    for j,(p,q,r) in enumerate(cp["app_cache"][0:]):
        if r is None or p not in forms or q not in forms:continue
        u,a=forms[p];v,c=forms[q];l=u+v
        if l>H:continue
        if j>=b and r in fresh and cp["id_pair"][r]==[p,q]:
            bad=fresh[r] not in one;bound[(l,bad,r in later)]+=1
            if bad:ex.append((j,r,[p,q],l,a,c,compact(fresh[r])[:55]))
        if r not in forms or forms[r][0]>l:forms[r]=(l,"("+a+","+c+")")
    print("later",len(later));print(seed,len(fresh),sum(v not in one for v in fresh.values()),bound,flush=True)
    return library,set(fresh.values())
if __name__=="__main__":
    x,a=record(54001);y,b=record(54007)
    one,res=pool(x|y)
    print("joint",len(x|y),len(a|b),len((a|b)-one),len(res),len((a|b)-one)-len(res),"cpu",process_time(),value.cache_info())
