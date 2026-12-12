"""Disjoint exercises: real expressions, explicitly artificial time and premise roles."""
from copy import deepcopy
from itertools import product
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra,X
from .turn import encode,finite,head
from .second import certify
from .checks import score,early
from .source import ROOT,operational
from .future import sealed_bank
from .run import plan_for
from .verify import adjudicate


def controls():
    p=plan_for("pilot");rows=sealed_bank(p)["results"];row=rows[0]
    need(row["seed"]==54001 and all(early(r["earliest"]) for r in rows),"invalid disjoint fixture")
    earlier=row["earliest"];cp=operational(p,54001)[0]["final_checkpoint"];a=Algebra(p,cp,cp)
    K,S=earlier["primitive_indices"];programs=0
    # All shape and atom combinations of depth-two left or right spines, plus branches.
    for i,j,k in product([K,S,X,2],repeat=3):
        for t in [((i,j),k),(i,(j,k)),((i,j),(k,X))]:
            q=encode(a,t,earlier,p)
            need(q["status"]=="VERIFIED" and q["meaning"]==digest(a.symbol(t)),"compiler control")
            programs+=1
    need(encode(a,(X,X),earlier,{**p,"raw_leaves":1})["at"]=="raw_leaf_budget"
         and encode(a,(X,X),earlier,{**p,"letter_cap":1})["at"]=="expanded_program_limit"
         and encode(a,(X,X),{"vote":False},p)["status"]=="NO_TURN","missing budget controls")
    # The old meaning is real. We deliberately assign it a synthetic new proof and
    # compare only to x. No invented parent or result is passed to the learner.
    x=(2,X);sides=((0,x),x);value=a.symbol(x);key=V.key(*sides)
    need(a.symbol(sides[0])==value and head(value)=="BOUND","illustrative equality")
    old=next(k for k in row["origins"] if k!=key);age=row["origins"][old]
    first={"ordinal":1,"lane":"expand","event":2,"key":key,"parents":[old],"explicit":[0]}
    label=digest(a.symbol(X));bank={label:(X,"projection",None)}
    comparison=a.separate(sides,bank,[label],[])
    need(comparison["status"]=="SEPARATED" and a.separate(sides,bank,[label],["?"])["status"]=="UNRESOLVED","comparison controls")
    l=digest(value);need(a.separate(sides,{l:(x,"same",None)},[l],[])["status"]=="UNRESOLVED","same meaning counted")
    scripts=[]
    for j in (1,0):
        rec=encode(a,sides[j],earlier,p);rec["side"]=j
        rec["concrete"]=finite(a,sides,rec,comparison);scripts.append(rec)
    rec={"ordinal":1,"first":first,"meaning":value,"open_inputs":list(map(V.J,sides)),"origins":[[0,old,age]],
         "contrast":comparison,"programs":scripts}
    table={"earliest":earlier,"origins":{old:age},"screen_limit":4,"period":row["period"],"tool_eids":row["tool_eids"],
           "register":{"unknown":[],"live_representatives":[[label,V.J(X),"projection",None]]}}
    ev={"ordinal":1,"event":2,"key":key,"parents":[old],"slots":[0],"active":True,"dormant":False,"class":l,
        "head":"BOUND","status":"SELECTED"}
    t={"counts":{"compared_live":1},"interim":{"unknown":[],"live_representatives":[]},"later_active":[key],"later_dormant":[],
       "terminal":{"active_red":[key],"balanced":[]},"vocabulary":row["tool_eids"],"live_order":digest([label]),
       "expansions":[ev],"tests":[rec]}
    ok=score(table,t)
    need(ok["H1"] and ok["H2"] and ok["outside_primitive"]==[0] and ok["counts"]["encoded_both"]==1,"positive control")
    shadow=deepcopy(t)
    for v in shadow["tests"][0]["programs"]:v.update(status="UNKNOWN",concrete=False)
    need(not score(table,shadow)["H2"],"unknown programs counted")
    bad=[]
    for i in range(10):
        q=deepcopy(t);r=q["tests"][0];z=r["programs"][0]
        if i==0:r["first"]["explicit"]=[]
        if i==1:r["contrast"]["by_comparator"][0][2]=r["contrast"]["inputs"][0][1]
        if i==2:r["first"]["lane"]="extract"
        if i==3:q["live_order"]="changed"
        if i==4:z["letters"]+=2
        if i==5:q["expansions"][0]["head"]="FREE"
        if i==6:z["program"][-1]=("L",5)
        if i==7:z["raw"]=V.J(X)
        if i==8:z["closed"]=V.J(((S,K),K))
        if i==9:z["program"][-1]=("R",S if z["program"][-1][1]==K else K)
        try:
            if i<6:score(table,q)
            else:certify(x,a.ids,a.m.graph,z,earlier)
        except ValueError:bad.append(i)
    need(len(bad)==10,"damaged control accepted")
    for yes in range(7):
        data=[{"seed":i,"scores":{"H1":i<yes,"H2":i<yes}} for i in range(6)]
        for field,tmin in (("H1",6),("H2",2)):
            hit,status=adjudicate(data,field,tmin)
            need(len(hit)==yes and (status=="SUPPORTED")== (yes>=tmin),"threshold")
    return {"program_controls":programs,"register_compiler":True,"thresholds":7,"rejected":len(bad),"both_votes":True,
            "fixture":"54001 old expression with synthetic new return and comparison to x; not observed growth",
            "positives":ok,"negatives":["old_meaning","censored_bank","censored_programs","no_turn","raw_limit","letter_limit"]}


if __name__=="__main__":
    z=controls();write(ROOT/"results"/"pilot_controls.json",z)
    print("controls",z["program_controls"],z["rejected"],z["both_votes"])
