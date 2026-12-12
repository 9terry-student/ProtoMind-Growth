"""Exploratory P312 to P316 pilot controls; no acquisition or mature data."""
from fkc090.source import ROOT,operational,receipt,member
from fkc090.run import plan_for
from protomind_core.sk_engine import eval_demand,key_from_json,expr_from_json
from collections import Counter
from functools import lru_cache
from zipfile import ZipFile
from time import process_time
from pathlib import Path
import json
from fkc089.decoder import compact
from fkc089.judge import meaning

def scan(seed):
    cp=operational(plan_for("pilot"),seed)[0]["final_checkpoint"]
    f,r,_=receipt("pilot",seed)
    with ZipFile(f) as fh:t=member(fh,r,f"{seed}/shared-P316.trace.json.gz")[0]
    log=t["law_provenance"];periods=log["periods"];b=min(p["app"][0] for p in periods.values());prior=min(p["bank"][0] for p in periods.values())
    feedback={(r["fi"],r["ai"]):r for rows in log["feedback"].values() for r in rows}
    rules=[None if not q else (q[0],expr_from_json(q[1])) for q in cp["id_rules"]]
    ids=set(cp["online_law_snapshot"]["tool_eids"])
    def atom(i):return ("K","S")[i] if i<2 else ("D",i)
    @lru_cache(None)
    def exp(i,which):
        if i<2 or which==0 or (which==1 and i in ids) or (which==2 and i<prior):return atom(i)
        f,g=cp["id_pair"][i]
        if which==4:return atom(f),atom(g)
        return exp(f,which),exp(g,which)
    def test(a,b,i,j,w):
        q=eval_demand((exp(a,i),exp(b,j)),rules=rules,need_raw=True,**cp["config"]["limits"])
        if q[0] and w is not None:
            assert (q[2],q[4])==key_from_json(cp["id_key"][w])
        return q[1]
    cut=b;c=Counter();stats=Counter();ex=[];chall=[]
    for j,(a,b,w) in enumerate(cp["app_cache"][b:],b):
        z=feedback.get((a,b));actual=w is not None;fresh=actual and w>=prior and cp["id_pair"][w]==[a,b]
        tests={(x,y):test(a,b,x,y,w) for x,y in ((0,0),(1,1),(2,2),(3,3),(4,0),(0,4))}
        good=[k for k,i in tests.items() if i=="ok"];stats[(actual,fresh,(0,0) in good,(1,1) in good,(2,2) in good,(3,3) in good)]+=1
        if z and not (0,0) in good:chall.append([j,a,b,w,z["resolution_kind"],tests[(0,0)]])
        if not actual:continue
        for key,message in tests.items():
            if message=="ok":continue
            c[(key,fresh)]+=1
        for k,v in ((a,(4,0)),(b,(0,4))):
            if 2<=k<prior and (0,0) in good and not z and v not in good:
                c[("prior_one",fresh)]+=1;ex.append((j,k,[a,b,w],fresh,tests[v],k in ids))
    print(seed,cut,prior,len(feedback),stats,c,"feedback unique",len(chall),chall[:2],"single",ex[:5],flush=True)
if __name__=="__main__":
    for s in [54001,54007]:scan(s)
    print("sec",process_time())
