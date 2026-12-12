"""Post hoc attribution: is the earlier context identity named, and where?"""
from collections import Counter
import json
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import X
from fkc084.source import ROOT

Y=("V",1)


def run():
    root=ROOT/"results";rows=json.loads((root/"confirmatory_cancellation.json").read_bytes())
    old=json.loads((root/"prospective_access.json").read_bytes())["results"]
    scores=json.loads((root/"confirmatory_verification.json").read_bytes())["by_world"]
    counts=Counter();hits=[]
    for x,r,w in zip(rows,old,scores,strict=True):
        need(x["seed"]==r["seed"]==w["seed"],"wrong history")
        for h in x["records"]:
            origin=h["origin"][0];k=h["context"]
            group="last_review" if origin==r["period"] else "older"
            counts[group]+=1
            for q in h["directions"]:
                if q["before"]["status"]!="NO" or q["after"]["status"] not in ("ONE","MANY"):continue
                a=q["first_receipt"];child=q["normalized"]
                z=a["applied_to"];g=z["parents"][1]
                need(z["explicit"]==[0,1] and z["parents"]==[k,g] and a["parents"]==[z["key"],g]
                     and q["after"]["trace"]==[[child,[],V.J(V.parse_key(child)[1])]],"unexpected route")
                l,v=V.parse_key(g);u,t=V.parse_key(child)
                need(not V.tvars(u) and not V.tvars(t) and v==X and l[1]==Y and l[0][1]==X and
                     not V.tvars(l[0][0]) and V.parse_key(k)==((X,u),(X,t)),"not literal projection")
                p=l[0][0];target=((p,t),X)
                need(V.parse_key(z["key"])==(target,u) and g in r["origins"] and g in r["online"],"different intermediate")
                counts[group+"_hit"]+=1;counts["outside_U"]+=int(not h["within_U"])
                counts["H2_overlap"]+=int(child in w["mixture"])
                hits.append({"seed":r["seed"],"prior":k,"origin":h["origin"],"projection":g,
                             "projection_origin":r["origins"][g],"new":child,"linked":a})
    print(dict(counts))
    write(ROOT/"retrospective/attribution.json",{"counts":dict(counts),"cases":hits})


if __name__=="__main__":run()
