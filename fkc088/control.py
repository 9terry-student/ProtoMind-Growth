"""Prospective mechanism controls on two disjoint initial states and one older calibration proof."""
import json
from copy import deepcopy
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra
from .run import plan_for
from .source import ROOT,PREVIOUS,operational
from .future import sealed_bank
from .sampling import tests,shape,countermodel
from .second import literal,disjoint,verify_translation
from .checks import score,tokens
from .verify import adjudicate


def controls():
    p=plan_for("pilot");rr=sealed_bank(p)["results"];local=0
    for r in rr:
        need(r["basis"]["vote"],"disjoint earlier certificate")
        c=r["basis"]["certificate"];local+=sum(len(q["steps"]) for q in c["proof"])
        need(not r["basis"]["levels"]["online"]["choice"],"unexpected online match")
    need(r["seed"]==54007 and local==42,"invalid fixture")
    cp=operational(p,54007)[0]["final_checkpoint"];a=Algebra(p,cp,cp)
    labels=r["basis"]["levels"]["active"]["choice"]
    options=literal(r["origins"],r["origins"]);s=disjoint(options)
    need(verify_translation(a,s,c),"unexpected initial reconstruction")
    for j in range(4):
        g=[list(z) for z in options];g[j]=[]
        need(disjoint(g) is None,"missing role survived")
    past=json.loads((PREVIOUS/"posthoc_disjoint_basis.json").read_bytes())
    event=next(k["example"] for k in past if k["seed"]==54007)
    prev=event["actual"];k=prev["key"];parents=prev["parents"]
    need(prev["event"]==154 and prev["ordinal"]==112 and parents[1]==labels[2],"wrong old proof")
    row={"ordinal":1,"event":154,"source":"crit_pair","key":k,"parents":parents,"explicit":[0,1],"slots":[1],
         "slot":1,"role":2,"younger":event["other_origin"],"fresh":True,"shape":shape(k),
         "active":False,"dormant":False,"status":"SELECTED"}
    probe=tests(a,row,2,labels)
    trial={"anchor_keys":labels,"in_constructor":[True]*4,"screen":[row],"tests":[probe],
           "terminal_active":labels,"terminal_dormant":[],"terminal":{"active_red":labels,"balanced":[],"online":[]},
           "vocabulary":r["tool_eids"],"budget":r["screen_limit"]}
    positive=score(r,trial);need(positive["H1"] and positive["H2"],"positive control")
    swap=V.key(*V.parse_key(k)[::-1]).replace("v0","v7")
    need(tokens(k)==tokens(swap) and shape(k)==shape(swap) and shape(k)!=shape(parents[0]),"symmetry or variable renaming")
    eq=V.parse_key(k)
    need(countermodel(a,[eq],eq,eq)["status"]=="NO_WITNESS","changed protected name")
    negative=deepcopy(trial);z=negative["tests"][0];z["models"][1]={"witness":None,"status":"NO_WITNESS","trials":[]}
    z["status"]="NO_DOUBLE_MODEL";need(not score(r,negative)["H2"],"one model counted as two")
    failed=[]
    for j in range(10):
        d=deepcopy(c);v=deepcopy(trial);q=v["screen"][0];z=v["tests"][0]
        if j==0:d["proof"][0]["steps"][0][2]=V.J(("V",2))
        if j==1:d["proof"][1]["steps"].pop()
        if j==2:d["countermodels"][1][1]=[25]
        if j==3:d["countermodels"][0][3][1]=d["countermodels"][0][3][0]
        if j==4:d["sources"][2][2]=0
        if j==5:q["younger"]=[1,"extract","control"]
        if j==6:q["parents"]=q["parents"][::-1]
        if j==7:z["bridge"]["middle"]=V.J(("V",8))
        if j==8:z["models"][1]["witness"][2][1]=z["models"][1]["witness"][2][0]
        if j==9:z["answers"]=z["answers"][:1]
        try:
            if j<5:verify_translation(a,s,d)
            else:score(r,v)
        except ValueError:failed.append(j)
    need(len(failed)==10,"damaged record accepted")
    for yes in range(7):
        data=[{"seed":i,"scores":{"H1":i<yes,"H2":i<yes}} for i in range(6)]
        for f in ("H1","H2"):
            hit,status=adjudicate(data,f,2);need(len(hit)==yes and (status=="SUPPORTED")== (yes>=2),"vote")
    return {"basis_calculus":True,"local_steps":local,"thresholds":7,"rejected":len(failed),
            "both_votes":True,"fixture":"earlier 54007 P308 event 154, synthetic one-return screen and retention; never P312 evidence",
            "positive":positive,"negative":["missing_groups","changed_protected_name","one_model","role_age","altered_proof"]}


if __name__=="__main__":
    q=controls();write(ROOT/"results"/"pilot_controls.json",q)
    print(q["local_steps"],q["rejected"],q["positive"])
