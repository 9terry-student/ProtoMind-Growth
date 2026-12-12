"""Post hoc: count which kinds of values are absent, without trusting unresolved comparisons."""
from collections import Counter
from functools import lru_cache
from fkc053.verify import need
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc089.decoder import compact


@lru_cache(None)
def parse(code):
    def walk(i):
        if code[i]=="a":
            f,j=walk(i+1);g,k=walk(j);return ("A",f,g),k
        if code[i]=="l":
            f,j=walk(i+1);return ("L",f),j
        j=code.index(".",i)
        return ("B",int(code[i:j])),j+1
    v,n=walk(0);need(n==len(code) and compact(v)==code,"bad closed spelling")
    return v


@lru_cache(None)
def signature(code):
    worker=Referee(60000);x=parse(code);n=k=0
    try:
        while True:
            x=worker.head(x)
            if x[0]!="L":break
            x=x[1];n+=1
        while x[0]=="A":k+=1;x=x[1]
    except (Censored,RecursionError):return None
    need(x[0]=="B" and x[1]<n,"not a head normal form")
    return n-1-x[1],k-n


if __name__=="__main__":
    from fkc091.source import ROOT
    from fkc058.run import write
    import json
    d=ROOT/"results"
    pool=json.loads((d/"pilot_access.json").read_bytes())["pooled"]
    x=json.loads((d/"pilot_verification.json").read_bytes())
    actual={z["value"] for q in x["lineages"] for z in q["future"]["trial"]["births"]
            if z["status"]=="NEW_VALUE"}-set(pool["resolved"])
    a=Counter(map(signature,actual));u=Counter(map(signature,pool["residuals"]))
    need(None not in a,"target has no head")
    remain=sum((a-u).values())-u[None]
    out={"targets":len(actual),"unassigned":u[None],"residuals":len(pool["residuals"]),
         "bound":max(0,remain),"before_unassigned":sum((a-u).values()),
         "groups":[[i,j,a[i,j],u[i,j]] for i,j in sorted((set(a)|set(u))-{None})]}
    write(d/"posthoc_pilot_head.json",out);print(out["unassigned"],out["before_unassigned"],out["bound"])
