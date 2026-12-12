"""A selected pilot result has two different old proofs, one a native critical overlap."""
from collections import Counter
from zipfile import ZipFile
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc058.run import write
from fkc077.space import Algebra,X
from fkc081.source import ROOT,operational,member
from fkc081.future import sealed_bank
from fkc081.run import plan_for
from fkc081.access import System,Assay,all_assign,exact
from fkc081.checks import Search

S=54007
W=(13,(13,(25,(24,X))))
U=((24,X),(13,13))
M=(13,((33,12),X))
V0=(8,(24,X))
ROOT_ARROW="(13,(13,(25,v0)))==(v0,(13,13))"
INNER="(13,(25,(24,v0)))==((33,12),v0)"
SECOND="(13,((33,12),v0))==(8,(24,v0))"
TARGET=V.key(U,V0)


def check():
    p=plan_for("pilot");base=ROOT/"results"
    r,=(v for v in sealed_bank(p)["results"] if v["seed"]==S)
    cp,h=operational(p,S);before=cp["final_checkpoint"]
    vr,=(u for u in json.loads((base/"pilot_verification.json").read_bytes())["lineages"] if u["seed"]==S)
    archive,=(q for q in json.loads((base/"pilot_archive_receipts.json").read_bytes()) if q["seeds"]==[S])
    with ZipFile(base/archive["name"]) as z:latest,_=member(z,archive,f"{S}/shared-P284.checkpoint.json.gz")
    need(latest["state_digest"]==vr["end_state_digest"] and vr["initial_checkpoint_sha256"]==h,"wrong seam")
    after=latest["final_checkpoint"];final=list(map(raw,after["online_law_snapshot"]["laws"]))
    alg=Algebra(p,before,after);assay=Assay(r,after,alg)
    old=Search(r["online"]);new=Search(final)
    q,=(z for z in vr["future"]["cases"] if z["key"]==TARGET);v=q["receipt"];e=v["applied_to"]
    need(v["event"]==130 and e["event"]==84 and e["source"]=="crit_pair" and e["parents"]==[INNER,ROOT_ARROW]
         and e["key"]==V.key(U,M) and v["parents"]==[e["key"],SECOND],"not the selected actual proof")
    need(q["status"]=="YOUNGER_BRIDGE" and q["self_selected"],"not an access event")
    target=vr["future"]["semantic_comparison"]["outcomes"][TARGET]
    need(target["status"]=="ALREADY_REPRESENTED" and all(assay.form(t)==("L",("L",("F",0))) for t in (W,U,M,V0)),"wrong common function")
    results=[];stats=Counter();retained=all(k in final for k in (ROOT_ARROW,INNER,SECOND))
    for i in [None]+r["input_order"]:
        w,u,m,y=(t if i is None else all_assign(t,i) for t in (W,U,M,V0))
        paths=[(w,ROOT_ARROW,(),u),(w,INNER,(1,),m),(m,SECOND,(),y)]
        for a,k,site,b in paths:
            need((k,0,site,b) in old.reductions(a) and (k,0,site,b) in set(assay.old.moves(a)),"missing fork path")
            if retained:need((k,0,site,b) in new.reductions(a),"missing retained fork")
        need((TARGET,0,(),y) in new.reductions(u),"actual orienting rule not available")
        stuck=(u!=y and not old.reductions(u) and not old.reductions(y))
        if stuck:need(old.bare(u) and old.bare(y),"not old normal forms")
        pre,post=assay.old.step(w),assay.present.step(w)
        first=assay.present.step(u);stable=not new.reductions(y)
        item={"input":i,"distinct_old_normal_forms":stuck,"new_direct":exact(first,TARGET,y),
              "new_right_stuck":stable,"old_w_priority":pre,"new_w_priority":post,"new_u_priority":first}
        results.append(item)
        if i is not None:
            stats["named_tests"]+=1;stats["old_fork"]+=int(stuck)
            stats["still_present_joined"]+=int(stuck and retained)
            stats["also_priority"]+=int(stuck and retained and item["new_direct"])
            stats["also_terminal"]+=int(stuck and retained and item["new_direct"] and stable)
    need(results[0]["distinct_old_normal_forms"] and results[0]["new_direct"],"no open normal-form fork")
    return {"seed":S,"W":V.J(W),"U":V.J(U),"M":V.J(M),"V":V.J(V0),"claim":q,"semantic":target,
            "old_rules":{k:r["origins"][k] for k in [ROOT_ARROW,INNER,SECOND]},
            "earlier_steps_retained":retained,"target":TARGET,"instances":results,"counts":dict(stats)}


if __name__=="__main__":
    out=check();write(ROOT/"retrospective/pilot_fork.json",out)
    print(out["earlier_steps_retained"],out["counts"],out["instances"][0])
