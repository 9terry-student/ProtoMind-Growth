"""Single post hoc bound-head case excluded by native-order cap. Never a vote."""
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra,substitute
from fkc087.source import ROOT,operational
from fkc087.run import plan_for
from fkc087.future import sealed_bank
from fkc087.turn import encode,finite,head
from fkc087.checks import distinct,compiled,primitive_obstruction


def examine():
    d=ROOT/"results";doc=json.loads((d/"confirmatory_verification.json").read_bytes())
    need(doc["complete"] and doc["counts"]["new_head_BOUND"]==1,"wrong cohort")
    f,e=next((r,x) for r in doc["lineages"] for x in r["future"]["trial"]["expansions"] if x.get("head")=="BOUND")
    need(e["status"]=="OUTSIDE_CAP" and e["ordinal"]==41,"not the post hoc exception")
    s=f["seed"];p=plan_for("confirmatory");r,=(q for q in sealed_bank(p)["results"] if q["seed"]==s)
    t=f["future"]["trial"];cp,h=operational(p,s)
    need(h==r["checkpoint"] and f["forecast_digest"]==digest(r) and t["vocabulary"]==r["tool_eids"],"seam")
    a=Algebra(p,cp["final_checkpoint"],cp["final_checkpoint"]);bank={};missing=[]
    for reg in (r["register"],t["interim"]):
        for key,term,kind,origin in reg["live_representatives"]:bank.setdefault(key,(V.T(term),kind,origin))
        missing+=reg["unknown"]
    need(digest(list(bank))==t["live_order"],"old dictionary changed")
    sides=list(map(substitute,V.parse_key(e["key"])));v,w=map(a.symbol,sides)
    need(v==w and head(v)=="BOUND" and primitive_obstruction(v) and e["class"]==digest(v),"not a bound head")
    test=a.separate(sides,bank,list(bank),missing);ok,values=distinct(test,len(bank),len(missing));programs=[]
    for i in sorted((0,1),key=lambda i:(V.size(sides[i]),i)):
        z=encode(a,sides[i],r["earliest"],p);z["side"]=i;z["concrete"]=finite(a,sides,z,test)
        need(compiled(z,r["earliest"],values,digest(v))==z["concrete"],"unconfirmed script")
        programs.append(z)
    return {"seed":s,"status":"POST_HOC_ONLY","receipt":e,"origin":[r["origins"].get(k) for k in e["parents"]],
            "classification":[k for k,v in t["terminal"].items() if e["key"] in v],
            "meaning":v,"contrast":test,"separated":ok,"programs":programs}


if __name__=="__main__":
    q=examine();out=ROOT/"results"/"posthoc_bound_head.json";need(not out.exists(),"already analyzed")
    write(out,q);print(q["seed"],q["origin"],q["classification"],q["meaning"],q["separated"],
        len(q["contrast"]["by_comparator"]),[(r.get("letters"),r.get("at"),r["concrete"]) for r in q["programs"]])
