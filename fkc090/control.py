"""Contrasting ambiguity and sufficiency on small artificial records; no mature outcomes."""
from copy import deepcopy
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from .self_theory import assemble,normal,I,TT
from .independent import inspect
from .compatibility import classify
from .checks import score
from .verify import adjudicate
from .source import ROOT


def controls():
    a="((0,0),v0)==v0";b="(v0,(0,0))==(0,v0)"
    c="(0,((0,0),(1,v0)))==((1,v0),(0,0))"
    d="(0,((0,0),(1,v0)))==(v0,(0,0))"
    old={a:[4,"extract","fixture"],b:[8,"extract","fixture"]}
    q=assemble(old,{a,b},{a},2);need(q["tests"][0]["selected_q"]==TT and normal(("A",TT,TT))==TT!=I,"alternative fixed point")
    need(not assemble({a:old[a]},{a},set(),2)["tests"] and not assemble({b:old[b]},{b},set(),2)["tests"],"one premise counted")
    # I = S K K; f = S I (K I); the second fixture tool is I.
    cp={"online_theory":{"teids":[6,3]},"id_pair":[None,None,[1,0],[2,0],[0,3],[1,3],[5,4]]}
    p={"periods":12,"symbolic_limits":[25000,100000]}
    need(inspect(p,old,set(old),{a},q,cp),"incorrect fixed-point fixture")
    r={"self":q,"period":8,"seal":digest(q),"tool_eids":[6,3],"active_red":[a],"balanced":[b],"online":[a]}
    record=[{"child":k} for k in [c,d,b,"((1,v0),(0,0))==(0,((0,0),(1,v0)))"]]
    events={z["child"]:[{"event":i,"lane":"extract","source":"fixture"}] for i,z in enumerate(record,1)}
    log={"audit":{"12":{"cycle":dict(carried_in_keys=[a,b],dormant_in_keys=[],dormant_out_keys=[d])}},
         "relations":{"12":{"events":record}}}
    trial=classify(p,r,cp,cp,log,set(old),events,{c})
    trial["terminal"]={"online":[c],"active_red":[c],"balanced":[]}
    pos=score(r,trial)
    need(pos["H1"] and pos["H2"] and pos["H3"] and pos["hits"]==[[1,0],[2,0]] and pos["universal"]==[[1,0]]
         and pos["counts"]["other_separated"]==1,"lost sufficiency contrast or counted repetition")
    subset=deepcopy(trial)
    subset["first_shapes"]=subset["first_shapes"][1:];subset["tests"]=subset["tests"][1:]
    need(score(r,subset)["H2"] and not score(r,subset)["H3"],"collapsed necessity and sufficiency")
    bad=[]
    for j in range(10):
        s=deepcopy(q);t=deepcopy(trial);x=s["tests"][0];v=t["tests"][0]
        if j==0:s["index"][0]["all"]=None;s["group_digest"]=digest(s["index"])
        if j==1:x["values"][2]=x["values"][1]
        if j==2:x["p"]=TT
        if j==3:x["selected_q"]=I
        if j==4:x["pair"]=x["pair"][::-1]
        if j==5:v["margin"]+=1
        if j==6:v["views"][2][0]=v["views"][2][1]
        if j==7:v["status"]="ALTERNATIVE_SURVIVES"
        if j==8:t["tests"].pop()
        if j==9:t["tests"][1]["other_omission"]["witness"][0]=0
        try:
            if j<5:inspect(p,old,set(old),{a},s,cp)
            else:score(r,t)
        except ValueError:bad.append(j)
    need(len(bad)==10,"changed evidence accepted")
    for yes in range(7):
        data=[{"seed":i,"scores":{f:i<yes for f in ("H1","H2","H3")}} for i in range(6)]
        for f in ("H1","H2","H3"):
            hit,status=adjudicate(data,f,2);need(len(hit)==yes and (status=="SUPPORTED")== (yes>=2),"threshold")
    return {"identified":True,"all_votes":True,"corruptions":10,"rejected":len(bad),"thresholds":7,
            "positive":pos,"fixture":"synthetic two-name history and four artificial returns; no acquisition data"}


if __name__=="__main__":
    q=controls();write(ROOT/"results"/"pilot_controls.json",q);print(q)
