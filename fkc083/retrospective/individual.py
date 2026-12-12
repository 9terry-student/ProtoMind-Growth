"""Exploratory: exact individual necessity in the registered set-dependent cases only."""
from collections import defaultdict,Counter
import json
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from fkc083.reach import Closure,decide,full_check
from fkc083.run import plan_for
from fkc083.source import ROOT
from fkc083.future import sealed_bank


def run():
    p=plan_for("confirmatory")
    rows=json.loads((ROOT/"results/confirmatory_verification.json").read_bytes())["lineages"]
    out={};counts=Counter()
    for o,r in zip(sealed_bank(p)["results"],rows,strict=True):
        s=o["seed"];f=r["future"];trial=f["trial"];N=set(trial["N"]);Q=trial["online"]
        need(s==r["seed"] and f["seed"]==s,"history")
        by_rule=defaultdict(list);notes={};out[str(s)]=notes
        for k in f["scores"]["dependent_keys"]:
            path=trial["dropped"][k]["transfer"]["trace"];notes[k]={}
            # Any N rule not used in this single explicit path is already avoidable.
            for g in sorted(N&{item[0] for item in path}):by_rule[g].append(k)
        for g,queries in sorted(by_rule.items()):
            reduced=Closure([v for v in Q if v!=g],p["max_states"],p["max_term"])
            for k in queries:
                z=decide(reduced,k);full_check(z,k,reduced.other)
                counts["probe_"+z["status"]]+=1;notes[k][g]=z
        hist=Counter()
        for k,h in notes.items():
            need(bool(h),"absent comparison")
            hist[sum(z["status"]=="NO" for z in h.values())]+=1
        print(s,len(notes),len(by_rule),dict(hist),flush=True)
        if s==54139:
            X=("V",0);Y=("V",1);a=(35,19);u=(27,(26,19))
            h=V.key((X,u),(X,19));k=V.key(((a,X),Y),X);w=V.key(((a,19),X),u);d=V.key(u,19)
            rec=trial["entered"][d]["first_receipt"];source=rec["applied_to"]
            need(o["origins"][h][0]==328 and o["origins"][k][0]==320 and {h,k}<=set(o["online"])
                 and source["event"]==148 and source["key"]==w and source["parents"]==[h,k] and source["explicit"]==[0,1]
                 and rec["event"]==215 and rec["parents"]==[w,k] and notes[h][d]["status"]=="NO","incomplete projection route")
        counts.update({"dependents_with_"+str(n)+"_necessary":v for n,v in hist.items()})
    write(ROOT/"retrospective/individual.json",{"counts":dict(counts),"by_history":out})
    print(dict(counts))


if __name__=="__main__":run()
