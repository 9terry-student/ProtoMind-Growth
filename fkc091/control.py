"""Verify size, time, ambiguity and voting with synthetic evidence before any mature catalogue."""
from copy import deepcopy
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc058.run import write
from .access import Closure
from .catalogue import catalogue,reduce_pair,combine_catalogues,domain
from .witness import threshold,validate_catalogue
from .checks import score,combined
from .verify import adjudicate
from .source import ROOT


def controls():
    i=("L",("B",0));dup=("L",("A",("B",0),("B",0)))
    q=catalogue([i]);parts=q["cardinalities"]
    need(parts==[[2,1],[4,4],[16,24],[80,160],[448,1120]] and validate_catalogue(q),"wrong count")
    u,flag=reduce_pair(dup,dup)
    need(not flag and u==("A",dup,dup) and reduce_pair(("L",i),u)==(i,True),"censor/erase failure")
    # Route 4 initially takes four leaves. A later alternative into 3 must
    # shorten 4 too, even though the application producing 4 preceded it.
    rows=[(0,1,2),(2,0,3),(3,1,4),(0,0,None),(1,1,3),(4,4,5)]
    at=threshold(rows,[0,1]);c=Closure([0,1])
    for j in range(len(rows)+1):
        need(all(c.size(e)==at(j,e) for e in range(6)),"prefix disagreement")
        if j<len(rows):c.add(j,*rows[j])
    need([at(j,4) for j in range(7)]==[None,None,None,4,4,3,3] and c.size(5) is None,"future leak")
    need(not domain(q,4)[1],"nonempty uncertainty in synthetic positive comparator")
    # A and B are artificial *labels* for checking scoring, not claimed lambda results.
    r={"period":8,"seed":327,"prior_ids":4,"prefix":8,"tool_eids":[3],"seal":digest(q),"catalogue":q}
    t={"seed":327,"raw_start":8,"raw_end":15,"inventory":digest(q),"new_ids":2,"before":4,"after":6,
       "births":[{"row":8,"period":9,"receipt":[3,3,4],"operand_costs":[1,1],"leaves":2,
                  "tree":[8,3,3],"terminal_cost":2,"subsequent_period":True,"status":"NEW_VALUE","value":"A",
                  "later_attempts":[11,12],"later_successes":[11],"corroborated":[11]},
                 {"row":11,"period":11,"receipt":[1,4,5],"operand_costs":[1,2],"leaves":3,
                  "tree":[11,1,[8,3,3]],"terminal_cost":3,"subsequent_period":True,"status":"NEW_VALUE","value":"B",
                  "later_attempts":[],"later_successes":[],"corroborated":[]}]}
    pos=score(r,t)
    need(pos["H1"] and pos["limits"]["4"]["lower_bound"]==2 and pos["later_room_bound"]["lower_bound"]==1,
         "positive or later deployment missed")
    bad=[]
    for j in range(10):
        a=deepcopy(r);b=deepcopy(t);x,y=b["births"]
        if j==0:a["prior_ids"]+=1
        if j==1:b["raw_start"]-=1
        if j==2:b["inventory"]="changed"
        if j==3:y["row"]=8
        if j==4:x["tree"][1]=99
        if j==5:y["tree"][2][0]=11
        if j==6:x["terminal_cost"]=3
        if j==7:x["subsequent_period"]=False
        if j==8:x["corroborated"]=[12]
        if j==9:a["catalogue"]["parts"][0]["charge"]=1;a["seal"]=b["inventory"]=digest(a["catalogue"])
        try:score(a,b)
        except ValueError:bad.append(j)
    need(len(bad)==10,"corruption went undetected")
    pool=combine_catalogues([q,q])
    need(pool["size"]==1 and pool["trees"]==1859,"pool duplicates")
    pool["residuals"]=["one artificial unresolved control"]
    def world(s,items):
        return {"seed":s,"trial":{"births":[dict(value=v,leaves=5,status="NEW_VALUE") for v in items]}}
    one=world(1,"AAB");two=world(2,"A");three=world(3,"C")
    yes=combined([one,two,three],pool);no=combined([one,two],pool)
    need(yes["H2"] and yes["pooled"]["lower_bound"]==2 and not no["H2"] and no["pooled"]["lower_bound"]==1
         and no["leaving_out"]["1"]["lower_bound"]==0 and no["leaving_out"]["2"]["lower_bound"]==1,
         "unsound pooled claim")
    for n in range(7):
        hit,status=adjudicate([{"seed":s,"scores":{"H1":s<n}} for s in range(6)],"H1",2)
        need(len(hit)==n and (status=="SUPPORTED")== (n>=2),"vote boundary")
    return {"corruptions":10,"rejected":len(bad),"thresholds":7,"census":True,"catalan":parts,
            "residual_erasure":True,"pooled_omission":True,"prefix_minimax":True,
            "fixture":"one acquired identity, censor-and-erase, symbolic scoring labels; no mature data"}


if __name__=="__main__":
    q=controls();write(ROOT/"results"/"pilot_controls.json",q);print(q)
