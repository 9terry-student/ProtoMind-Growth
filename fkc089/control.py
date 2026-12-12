"""Synthetic tests of inference, chronology and exclusions. Never learner input."""
from copy import deepcopy
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from .source import ROOT
from .verify import adjudicate
from .decoder import decode,compact,reduce
from .cross import proof,matching,spelling
from .forecaster import matrix,reachable
from .judge import meaning
from .checks import score


def controls():
    keys={"(0,v0)==(v0,v0)","((1,v1),v0)==(v1,v0)","(2,v0)==(v0,0)","((3,v0),v1)==(1,v0)"}
    v,d=decode(keys,4,100000)
    need(v==proof(keys,4,d)[0] and d["direct"]==[0,1] and [compact(v[i]) for i in range(4)]
         ==["la0.0.","l0.","la0.la0.0.","ll1."],"direct, transitive or variable-order control")
    need(spelling(meaning([2,0]))=="ll1." and spelling(meaning([2,[0,["L",1,1]]]))=="lla1.l1.","binder levels")
    for bad in [{"(0,v0)==(1,v0)"},{"((0,v0),v0)==v0"},{"(0,v0)==v1"},set()]:
        a,q=decode(bad,2,100000);need(not a and a==proof(bad,2,q)[0],"tautological source")
    extra={"((0,1),v0)==(v0,v0)","(2,v0)==((0,1),v0)"}
    z,y=decode(extra,3,100000)
    need(set(z)=={2} and z==proof(extra,3,y)[0] and z[2]==v[0] and not y["direct"],"compound not distinguished")
    need(reduce(("A",v[0],v[0]),120) is None,"divergence not censored")
    names=[2,3,4,5];rows=[[4,5,6],[6,5,None]]
    m=matrix(names,rows,v,d["direct"],20000);matching(names,rows,v,d["direct"],m)
    need(len(m["forecasts"])==7 and all(row[:2]!=[6,5] for row in m["forecasts"]),"uncertain earlier root admitted")
    need(reachable([[4,3,8],[2,3,4],[8,2,9],[7,6,7],[2,9,None]],[2,3])=={2,3,4,8,9},"transitivity or ungrounded cycle")
    r={"tool_eids":names,"decoder":d,"online_decoder":d,"matrix":m,"seal":digest([d,d,m])}
    i,=(j for j,q in enumerate(m["forecasts"]) if q[:2]==[5,6])
    need(m["forecasts"][i][2:] == ["llla0.0.",True],"wrong composition")
    report={"checked":[0,1,2,3],"names":[[k,"VERIFIED"] for k in range(4)],"verified_direct":[0,1],"warrant_counts":{"VERIFIED":4}}
    row={"row":2,"forecast":i,"receipt":[5,6,7],"outside_direct":True,"first_result":True,
         "formation_pair":True,"inputs":[3,2,3],"answer":"llla0.0.","status":"CHECKED","new_id":True,"old_meaning":False}
    trial={"active":report,"online":report,"earlier_ids":7,"earlier_meanings":7,"prefix":2,"total":3,
           "nonforecasts":0,"observed":[row],"distinct_checked_answers":1,"distinct_checked_old":0,"earlier_seal":r["seal"]}
    positive=score(r,trial);need(positive["H1"] and positive["H2"],"missed synthetic positives")
    for delta in [dict(answer=None,status="NATIVE_EMPTY",receipt=[5,6,None],new_id=False,old_meaning=None),
                  dict(answer="l0.",status="MISMATCH",old_meaning=True),dict(old_meaning=True)]:
        q=deepcopy(trial);q["observed"][0].update(delta);q["distinct_checked_old"]=int(bool(delta.get("old_meaning")))
        if delta.get("status")=="NATIVE_EMPTY":q["distinct_checked_answers"]=0
        need(not score(r,q)["H2"],"negative control survived")
    bad=[]
    for j in range(10):
        g=deepcopy(d);table=deepcopy(m);test=deepcopy(trial);rec=test["observed"][0]
        if j==0:g["warrants"][0][-1]="ll1."
        if j==1:g["warrants"][-1][1]+=1
        if j==2:g["warrants"][-1][5]=[]
        if j==3:g["direct"].append(3)
        if j==4:table["forecasts"][i][2]="l0.";table["table_digest"]=digest(table["forecasts"])
        if j==5:table["direct_digest"]="altered"
        if j==6:rec["row"]=1
        if j==7:rec["receipt"]=[6,5,7]
        if j==8:rec["outside_direct"]=False
        if j==9:rec["new_id"]=False
        try:
            if j<4:proof(keys,4,g)
            elif j<6:matching(names,rows,v,d["direct"],table)
            else:score(r,test)
        except ValueError:bad.append(j)
    need(len(bad)==10,"accepted altered evidence")
    for yes in range(7):
        data=[{"seed":i,"scores":{"H1":i<yes,"H2":i<yes}} for i in range(6)]
        for f in ("H1","H2"):
            hit,status=adjudicate(data,f,2);need(len(hit)==yes and (status=="SUPPORTED")== (yes>=2),"threshold")
    return {"unanchored":True,"both_votes":True,"corruptions":10,"rejected":len(bad),"thresholds":7,
            "positive":positive,"negative":["cycle","repeated_arg","extra_variable","empty","divergence","old_unresolved_root",
               "missing_witness","mismatch","old_value"],"fixture":"only synthetic; no mature data"}


if __name__=="__main__":
    q=controls();write(ROOT/"results"/"pilot_controls.json",q);print(q)
