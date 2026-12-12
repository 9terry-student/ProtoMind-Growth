"""Post hoc display of exact three-leaf exclusions, separate from both primary votes."""
from functools import lru_cache
from fkc053.verify import need
from fkc053 import lambda_check as L
from fkc058.run import write
from fkc089.decoder import compact
from fkc091.catalogue import domain
from fkc091.source import ROOT
from fkc091.retrospective.partial import parse
import json


def pretty(t,vars=()):
    if t[0]=="B":return vars[-1-t[1]]
    if t[0]=="L":
        name="xyzuvwprst"[len(vars)] if len(vars)<10 else "q"+str(len(vars))
        return "λ"+name+"."+pretty(t[1],vars+(name,))
    return "("+pretty(t[1],vars)+" "+pretty(t[2],vars)+")"


def examples():
    d=ROOT/"results";b=json.loads((d/"prospective_access.json").read_bytes())
    x=json.loads((d/"confirmatory_verification.json").read_bytes());all_names=b["pooled"]
    full=set(all_names["resolved"]);out=[]
    for r,obs in zip(b["results"],x["lineages"],strict=True):
        q=r["catalogue"];candidates=obs["future"]["scores"]["specific_three"]
        yes,no=domain(q,3)
        need(r["seed"]==obs["seed"] and (not no or not candidates),"unjustified designation")
        lookup={0:L.K,1:L.S,**{k:parse(v) for k,v in zip(r["tool_eids"],q["names"],strict=True)}}
        def probe(t):
            if type(t) is int:return lookup[t],str(t),{t}
            _,u,v=t
            a,h,s=probe(u);b,k,l=probe(v)
            return L.norm(("A",a,b)),"("+h+" "+k+")",s|l
        shown=[]
        for z in obs["future"]["trial"]["births"]:
            if z["leaves"]!=3 or z["value"] not in candidates:continue
            v,t,slots=probe(z["tree"]);code=compact(v)
            need(code==z["value"] and code not in yes,"wrong example")
            defs=[[i,pretty(lookup[i])] for i in sorted(slots)];p=pretty(v)
            shown.append(dict(seed=r["seed"],period=z["period"],result=z["receipt"][2],row=z["row"],syntax=t,
                            full_pool_known=code in full,normal=p,meanings=defs,code=code,
                            length=sum(len(u) for i,u in defs)+len(p)))
        need(set(candidates)=={z["code"] for z in shown},"missing display")
        out.extend(shown)
    out.sort(key=lambda z:(z["length"],z["seed"],z["row"]))
    write(d/"posthoc_examples.json",out);return out


if __name__=="__main__":
    out=examples()
    for x in out[:2]:print(x)
    print("3-leaf exact cases; full comparator recovered",len(out),sum(x["full_pool_known"] for x in out))
