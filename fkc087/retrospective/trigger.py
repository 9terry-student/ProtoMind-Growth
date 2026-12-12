"""Disjoint exploratory derivations. No mature data and no learner intervention."""
import json
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra
from fkc087.source import ROOT,operational
from fkc087.run import plan_for
from .basis import inventory,choose,witness,change_check,values,names,normal


def test(p,r,pilot):
    s=r["seed"];cp=operational(p,s)[0]["final_checkpoint"];a=Algebra(p,cp,cp)
    group=inventory(r["origins"],r["origins"]);chosen=choose(group);need(chosen,"pilot roles absent")
    w=witness(a,chosen);keys=[q[2] for q in chosen]
    rows=pilot["future"]["trial"]["expansions"]
    used=[[z["event"] for z in rows if k in z["parents"]] for k in keys]
    example=None
    if s==54007:
        z,=(q for q in rows if q["event"]==154)
        other,anchor=z["parents"];need(anchor==keys[2] and z["status"]=="SELECTED","W clue")
        h=V.parse_key(z["key"]);other_pair=V.parse_key(other)
        base=[V.parse_key(k) for k in keys]
        need(normal(a,h[0])==normal(a,h[1]) is not None and normal(a,other_pair[0])==normal(a,other_pair[1]) is not None,
             "false actual relation")
        altered=[]
        for j,old in [(13,base),(3,base[:2]+base[3:]+[other_pair])]:
            answer=change_check(a,old,h,{j:values(a)["K"]})
            need(answer,"missed counterexample")
            altered.append([j,"K",answer])
        example={"actual":z,"other_origin":r["origins"][other],"counterexamples":altered}
    return {"seed":s,"quantities":list(map(len,group)),"basis":w,"uses":used,"example":example}


if __name__=="__main__":
    d=ROOT/"results";p=plan_for("pilot");bank=json.loads((d/"pilot_access.json").read_bytes())["results"]
    doc=json.loads((d/"pilot_verification.json").read_bytes());need(doc["complete"],"pilot first")
    records=[test(p,r,v) for r,v in zip(bank,doc["lineages"],strict=True)]
    for z in records:print(z["seed"],z["quantities"],z["basis"]["sources"],[len(q["steps"]) for q in z["basis"]["proof"]],
         z["basis"]["indispensable_for_this_demonstration"],list(map(len,z["uses"])))
    out=d/"posthoc_disjoint_basis.json";need(not out.exists(),"previous result present");write(out,records)
