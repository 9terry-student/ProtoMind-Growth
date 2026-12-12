"""Separate finite prediction access from later native experience and actual proof roles."""
import argparse,json,os,sys
from collections import Counter
from pathlib import Path
from time import process_time
from fkc045 import verify as V
from fkc046.verify import canonical
from fkc047.observe import digest
from fkc053.verify import raw,need,kpair
from fkc053 import lambda_check as L
from fkc058.run import write
from fkc065.ground import Ledger
from fkc070.bank import closed_values,closed_receipt
from fkc072.assay import verify_feedback
from fkc074.assay import joined
from . import index
from .audit import checked
from .evidence import G,ROW,COLUMN,U,W,active
from .future import sealed_bank
from .run import plan_for
from .source import PREVIOUS


def anchors(c,s):
    v=json.loads((PREVIOUS/f"{c}_verification.json").read_bytes())
    d,=(r["detached"] for r in v["lineages"] if r["seed"]==s)
    keys={}
    if d["H1"]:
        e,=(r for r in d["screen"]["reviewed"] if r["status"]=="SELECTED")
        keys[e["child"]]="P300_or_P260_selected"
    if s==54113:
        need(c=="confirmatory" and G in keys,"lost actual prior generalization")
        keys.update({G:"G",ROW:"row",COLUMN:"column",U:"U",W:"W"})
        family=json.loads((PREVIOUS.parent/"retrospective"/"cross_axis.json").read_bytes())
        need(family["generalization"]==G and family["period"]==300 and family["seed"]==54113,"wrong prior family")
        keys.update({r["child"]:"birth_revision_child" for r in family["same_review"]})
    return keys


def uptake(p,s,before,after,tr,history,bank):
    t=p["periods"];b=p["boundary"];j=str(t);c=p["cohort"]
    ld=Ledger({b:before,t:after},[b,t]);closed=closed_values(after);stats=Counter()
    proofs={k:dict(period=v[0],lane=v[1],source=v[2]) for k,v in history["proofs"].items()}
    tracked=anchors(c,s)
    need(set(tracked)<=proofs.keys(),"target has no earlier proof")
    actual=verify_feedback(ld,tr,before,after,proofs,closed,stats)
    feedback={i:z for i,z in actual.items() if any(law["key"] in tracked for law in z["active_native_rules"])}
    exposures={}
    cy=tr["audit"][j]["cycle"];call=tr["calls"][j];obs=tr["constructor_inputs_exact"][j]
    start=set(active(before));end=set(active(after));carry=set(cy["carried_in_keys"])
    snap={raw(x) for x in before["online_law_snapshot"]["laws"]}
    entries={raw(z):[k,i] for k in ("red","bal") for i,z in enumerate(obs[k])}
    need(entries.keys()==set(cy["expansion_input_keys"]) and end==set(cy["active_out_keys"]),"boundary inventory")
    for k,label in tracked.items():
        exposures[k]={"label":label,"active_at_entry":k in start,"in_rewrite_snapshot":k in snap,"carried":k in carry,
            "explicit_input":k in entries,"active_at_exit":k in end,"dormant_at_exit":k in cy["dormant_out_keys"],
            "feedback_rows":sorted(i for i,q in feedback.items() if any(a["key"]==k for a in q["active_native_rules"])),"parents":[]}
    recent={canonical(*V.parse_key(k)) for k in (proofs.keys()|history["extra_observations"].keys())}
    nt=0;values=L.tool_terms(after,ld.tools)
    for i,e in enumerate(tr["relations"][j]["events"],1):
        k=e["child"];tag=canonical(*V.parse_key(k));fresh=tag not in recent;recent.add(tag)
        stats["all_"+e["lane"]]+=1
        if fresh:stats["first_"+e["lane"]]+=1
        if e["lane"]=="expand":
            nt+=1;roles=joined(e,call["events"][nt-1],nt,entries)
            need([r["key"] for r in roles]==list(map(kpair,call["raw"][k].get("parent_laws",[]))),"raw parent slots")
        for pos,h in enumerate(e["parents"]):
            if h not in tracked:continue
            lane=e["lane"]
            need(L.opens(L.parse_eq(k),values),"recorded later consequence failed")
            result={"event":i,"lane":lane,"source":e["source"],"slot":pos,"child":k,"first_spelling":fresh,
                    "active_at_exit":k in end,"ordered_parents":e["parents"]}
            if lane=="expand":
                result.update(expansion_ordinal=nt,explicit=roles[pos]["actual_context"] is not None)
            if lane=="revision":result.update(role="original_revised" if pos==0 else "rewrite_rule")
            exposures[h]["parents"].append(result)
            stats["tracked_parent_slots_"+lane]+=1
    need(nt==len(call["events"])==len(call["raw"]),"native return count")
    stats["inherited_additional_reviews"]=len(tr["relations"][j]["visits"])
    for q in tr["relations"][j]["visits"]:stats["additional_"+q["action"]]+=1
    future=[]
    if s==p["focus"]:
        for row in bank["result"]["candidates"]:
            f,y,r=row["target"];v=ld.pairs.get((f,y));obj={"ordinal":row["ordinal"],"target":[f,y,r],"access":row["status"]}
            if not v:obj["uptake"]="NOT_OBSERVED"
            else:
                idx,result=v;need(idx>=ld.cuts[b],"not an unattempted pair at the forecast boundary")
                ts,=(q for q,scope in tr["law_provenance"]["periods"].items() if scope["app"][0]<=idx<scope["app"][1])
                obj.update(row=idx,period=int(ts),observed=result)
                if result is None:obj["uptake"]="ATTEMPT_NO_VALUE"
                else:
                    obj["receipt"]=closed_receipt(ld,idx,closed)
                    need(closed(result)==closed(r),"future recorded outcome contradicts prediction")
                    obj["uptake"]="SAME_EID" if result==r else "SAME_NORMAL_FORM"
                    obj["verified_feedback"]=idx in actual
                    obj["verified_G_use"]=idx in exposures[G]["feedback_rows"]
                    if idx in actual:obj["feedback_kind"]=actual[idx]["resolution_kind"]
            future.append(obj)
    return {"counts":dict(stats),"exposures":exposures,"verified_tracked_feedback":{str(i):z for i,z in feedback.items()},
            "root_outcomes":future,"prediction_bank":bank["result_digest"] if bank else None}


def verify(c,dest,out,s):
    p=plan_for(c);need(s in p["seeds"] and not out.exists(),"unexpected repeated report")
    bank=sealed_bank(p) if c=="confirmatory" else None
    source,h,cp,trace,proof=checked(dest,p,s);start=process_time()
    record=uptake(p,s,source["final_checkpoint"],cp["final_checkpoint"],trace,index.read(p,s),bank)
    r={"seed":s,"end_state_digest":cp["state_digest"],"initial_checkpoint_sha256":h,"verified_replays":[proof],
       "acquisition":trace["acquisition"],"maxrss_process_kib":trace["maxrss_process_kib"],"verified_end":p["periods"],
       "detached":record,"plan_digest":digest(p),"verifier_assay_cpu_s":process_time()-start}
    q={"cohort":c,"status":"PASSED","complete":False,"H1_status":"PARTIAL","lineages":[r],
       "completed_native_replay_cpu_s":proof["cpu_s"]}
    out.parent.mkdir(parents=True,exist_ok=True);write(out,q)
    print(s,cp["state_digest"],record["counts"],flush=True)


def summary(p,rows):
    need([r["seed"] for r in rows]==p["seeds"],"incomplete new horizon")
    c=p["cohort"];z=sealed_bank(p) if c=="confirmatory" else None
    total=Counter();success=[];events=Counter();n=0
    for x in rows:
        s=x["seed"];d=x["detached"]
        need(x["initial_checkpoint_sha256"]==p["source_sha256"][str(s)] and x["verified_end"]==p["periods"]
             and x["plan_digest"]==digest(p) and [a["period"] for a in x["verified_replays"]]==p["blocks"]
             and x["verified_replays"][-1]["actual_state"]==x["end_state_digest"]
             and d["prediction_bank"]==(z["result_digest"] if z else None),"changed proof horizon or access table")
        total.update(d["counts"])
        if s==p["focus"]:
            need([v["ordinal"] for v in d["root_outcomes"]]==[r["ordinal"] for r in z["result"]["candidates"]],"missing registered root")
            for v in d["root_outcomes"]:
                events[v["uptake"]]+=1;n+=1
                if v["access"]=="UNIQUE_DIRECT_ROOT":success.append(v["ordinal"])
        else:need(not d["root_outcomes"],"mixed worlds")
    status="PILOT_ONLY" if z is None else ("SUPPORTED" if len(success)>=p["positive_roots_min"] else "NOT_SUPPORTED")
    return {"cohort":c,"status":"PASSED","H1_status":status,"complete":True,"counts":dict(total),"screened":n,
            "certified_unique_root_ordinals":success,"future_uptake":dict(events),"lineages":rows}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("out",type=Path);a.add_argument("seed",type=int);x=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("frozen execution")
    verify(x.cohort,x.source,x.out,x.seed)
