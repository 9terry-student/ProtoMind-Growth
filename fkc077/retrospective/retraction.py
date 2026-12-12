"""One exploratory P268 split map which arose before the mature run; never a learner target."""
from collections import Counter
import json
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc065.ground import Ledger
from fkc077 import index
from fkc077.run import plan_for
from fkc077.source import ROOT,member,operational
from fkc077.space import Algebra,X


def yoke():
    p=plan_for("pilot");s=54001;d=ROOT/"results";b=p["boundary"];t=p["periods"];j=str(t)
    check=json.loads((d/"pilot_verification.json").read_bytes());record,=(v for v in check["lineages"] if v["seed"]==s)
    src=operational(p,s)[0]["final_checkpoint"];rq,=(q for q in json.loads((d/"pilot_archive_receipts.json").read_bytes()) if q["seeds"]==[s])
    with ZipFile(d/rq["name"]) as z:
        cp,_=member(z,rq,f"{s}/shared-P{t}.checkpoint.json.gz");tr,h=member(z,rq,f"{s}/shared-P{t}.trace.json.gz")
    need(record["end_state_digest"]==cp["state_digest"]==tr["state_digest"],"mixed origin")
    cp=cp["final_checkpoint"];ld=Ledger({b:src,t:cp},[b,t]);a=Algebra(p,src,cp)
    D=lambda x:(28,x);E=lambda x:((15,x),26);P=lambda x:E(D(x))
    key=V.key(D(E(X)),X);past=index.read(p,s)
    need(key not in past["proofs"] and key not in past["extra_observations"],"earlier key")
    rel=tr["relations"][j]["events"];cycle=tr["audit"][j]["cycle"]
    (event,anchor),=((i,z) for i,z in enumerate(rel,1) if z["child"]==key)
    need(anchor["lane"]=="extract" and anchor["source"]=="shared_abs" and anchor["typed"]["support"]==2 and
         key in cycle["active_out_keys"] and key in cycle["expansion_input_keys"],"wrong birth")
    actual=[];terms=anchor["typed"]["witness_sample"]
    for left,arg in terms:
        need(V.T(left)==D(E(arg)) and type(arg) is int,"wrong witness tree")
        x=ld.tools[arg];seq=[]
        for u in ((15,X),E(X),D(E(X))):
            out,_,i=ld.eval(u,x)
            need(out==ld.rows[i][2] and (ld.pairs[tuple(ld.rows[i][:2])]==(i,out)),"inconsistent exact support")
            seq.append([i,*ld.rows[i]])
        need(seq[-1][-1]==x and a.probe(D(E(X)),arg)==a.values[arg],"native support and independent computation")
        actual.append({"input_tool":arg,"eid":x,"evaluation":seq,"last_added_at_current_review":seq[-1][0]>=ld.cuts[b]})
    need([z["input_tool"] for z in actual]==[33,9] and [z["last_added_at_current_review"] for z in actual]==[False,True],"late vs earlier support")
    last=actual[1]["evaluation"][-1]
    bounds=tr["law_provenance"]["periods"][j]["app"]
    need(bounds[0]<=last[0]<bounds[1],"not the final period")
    has_feedback=any((r["fi"],r["ai"])==tuple(last[1:3]) for r in tr["law_provenance"]["feedback"][j])
    def same(t1,t2):
        left=a.symbol(t1);right=a.symbol(t2)
        need(left is not None and left==right,"failed algebraic consequence")
        return {"a":V.J(t1),"b":V.J(t2),"normal_form":left}
    K=len(a.ids)-2
    equations=[same((26,(K,X)),X),same(D(E(X)),X),same(P(P(X)),P(X)),same(D(P(X)),D(X)),
               same(P(E(X)),E(X)),same(D(4),D(26)),same(P(4),26),same(P(26),26)]
    need(a.values[4]!=a.values[26] and a.symbol(P(X))!=a.symbol(X),"projection would be trivial")
    def receipt(t0,arg,result):
        val,_,row=ld.eval(t0,ld.tools[arg])
        need(val==result and row<ld.cuts[b],"composition was not previously experienced")
        return [row,*ld.rows[row]]
    common=ld.eval(D(X),ld.tools[4])[0]
    data=[]
    for arg in (4,26):
        row=receipt(D(X),arg,common);fixed=receipt((15,D(X)),arg,ld.eval((15,D(X)),ld.tools[arg])[0])
        end=receipt(P(X),arg,ld.tools[26])
        data.append({"input_tool":arg,"D_then_E":[row,fixed,end]})
    selected=record["detached"]["selected"];screen=record["detached"]["screen"]
    used=[r for r in screen if key in r["ordered_parents"]]
    consequences=[{"ordinal":z["ordinal"],"key":z["key"],"earlier_partner":z["prior_explicit_roles"],
                   "current_active":z["active_at_exit"],"other_prior_classes":len(q["assessment"]["by_comparator"]),
                   "number_of_distinct_outputs":q["assessment"]["outputs"]}
                  for q in selected if q["assessment"]["status"]=="SEPARATED"
                  for z in [screen[q["ordinal"]-1]] if z in used]
    return {"status":"POST_LOCK_DISJOINT_PILOT_INTERPRETATION","seed":s,"period":t,"trace_sha256":h,
            "tool_forms":{str(i):a.values[i] for i in [4,15,26,28]},"extraction_ordinal":event,
            "actual_extraction":anchor,"closed_supports":actual,"cache_cut":ld.cuts[b],"later_row_success_feedback":has_feedback,
            "human_notation":{"D":"28 x","E":"(15 x) 26","P":"E(D(x))","primitive_K_extra_index":K},
            "human_deductions":equations,"earlier_reverse_receipts":data,
            "P_in_pre_expansion_live_book":digest(a.symbol(P(X))) in {r[0] for r in record["detached"]["earlier_book"]["live_representatives"]},
            "actual_proof_uses":len(used),"use_classes":dict(Counter(z["status"] for z in used)),"separated":consequences}


if __name__=="__main__":
    z=yoke();write(ROOT/"retrospective"/"retraction.json",z)
    print(z["use_classes"],z["later_row_success_feedback"],z["earlier_reverse_receipts"],flush=True)
