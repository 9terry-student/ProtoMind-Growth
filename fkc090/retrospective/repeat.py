"""Pilot-only approximation with a potentially repeated name. A limit does not show divergence."""
from fkc090.source import operational
from fkc090.run import plan_for
from fkc053 import lambda_check as L
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc089.decoder import compact
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
from time import process_time

def measure(seed):
 cp=operational(plan_for("pilot"),seed)[0]["final_checkpoint"];ids=cp["online_law_snapshot"]["tool_eids"]
 names=L.tool_terms(cp,ids)
 classes=defaultdict(list);coverage=set()
 for i,f in enumerate(names):
    d={"K":L.K,"S":L.S,"X":f}
    issues=[]
    for a,b,c in product(d,repeat=3):
        for desc,t in [(a+b+c,("A",("A",d[a],d[b]),d[c])),(a+"("+b+c+")",("A",d[a],("A",d[b],d[c])))]:
            if desc.count('X')<2:continue
            try:q=Referee(1500).full(t);coverage.add(q)
            except (Censored,RecursionError):issues.append(desc)
    try:q=Referee(1500).full(("A",f,f));coverage.add(q)
    except (Censored,RecursionError):issues.append("XX")
    if issues:classes[tuple(issues)].append([i,compact(f)])
 print(seed,"failed classes",sum(map(len,classes.values())),len(classes),"coverage",len(coverage))
 for x,ls in classes.items():print(x,ls)
if __name__=="__main__":
    for s in [54001,54007]:measure(s)
    print(process_time())
