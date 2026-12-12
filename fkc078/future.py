"""Natural follow-through, wholly separate from intervention and its verdict."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import raw,need,kpair
from fkc053 import lambda_check as L
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc072.assay import verify_feedback
from fkc074.assay import joined
from fkc077.assay import active
from fkc077.space import Algebra,only_named,substitute,free
from fkc077.checks import coverage
from .choice import get


def labels(p,s):
    if str(s) not in p["target_counts"]:return {}
    cfg=get(p,s);out={}
    for r in cfg["ordered_targets"]:
        out[r["key"]]="operation";out[r["new_key"]]="new_parent";out[r["old_key"]]="old_parent"
    need(len(out)==len(cfg["participants"])+len(cfg["ordered_targets"]),"role collision")
    return out


def next_meanings(p,before,after,history,tr,pending):
    if not pending:return {"status":"NO_DIRECT_EXPANSION","assays":[]}
    j=str(p["periods"]);cy=tr["audit"][j]["cycle"];rel=tr["relations"][j]
    prior=history["proofs"].keys()|history["extra_observations"].keys()
    prior.update(cy["expansion_input_keys"],cy["base_keys"],cy["carried_in_keys"],cy["dormant_in_keys"],active(before))
    prior.update(q["child"] for q in rel["events"] if q["lane"]=="extract")
    alg=Algebra(p,before,after);book,live,rec=alg.book(prior)
    rec.update(old_tool_eids=list(alg.ids[:alg.k]),order=alg.order)
    seen=set();assays=[];screen=[]
    for row in pending:
        k=row["child"];a,b=V.parse_key(k);z=dict(row);screen.append(z)
        if a==b or not (V.is_app(a) and V.is_app(b) and V.tvars(a) and V.tvars(b) and len(V.tvars(a)|V.tvars(b))==1
                        and only_named(a,alg.k) and only_named(b,alg.k)):
            z["status"]="INELIGIBLE";continue
        pair=tuple(map(substitute,(a,b)));v,w=map(alg.symbol,pair)
        if v is None or w is None:z["status"]="SYMBOL_CENSORED";continue
        need(v==w,"future proof changed meaning");z["form"]=digest(v)
        if not free(v):z["status"]="CONSTANT";continue
        if v in book:z["status"]="PREVIOUS";continue
        if v in seen:z["status"]="REPEATED";continue
        seen.add(v)
        if len(assays)>=p["tracked_class_cap"]:z["status"]="BEYOND_CAP";continue
        result=alg.separate(pair,book,live,rec["unknown"])
        status="SEPARATED" if coverage(result,rec) else "UNRESOLVED"
        z["status"]=status;assays.append({"ordinal":row["ordinal"],"key":k,"certificate":result})
    return {"status":"OBSERVED","book":rec,"screen":screen,"assays":assays,"stats":dict(alg.stats)}


def follow(p,s,before,after,tr,history):
    t=p["periods"];b=p["boundary"];j=str(t);ld=Ledger({b:before,t:after},[b,t]);stats=Counter()
    proof={k:dict(period=v[0],lane=v[1],source=v[2]) for k,v in history["proofs"].items()}
    watched=labels(p,s);need(watched.keys()<=proof.keys(),"missing target chronology")
    feedback=verify_feedback(ld,tr,before,after,proof,closed_values(after),stats)
    used={i:z for i,z in feedback.items() if any(a["key"] in watched for a in z["active_native_rules"])}
    inputs=tr["constructor_inputs_exact"][j];call=tr["calls"][j];cy=tr["audit"][j]["cycle"]
    context={raw(z):[group,i] for group in ("red","bal") for i,z in enumerate(inputs[group])}
    start=active(before);end=active(after);carry=set(cy["carried_in_keys"])
    snapshot={raw(z) for z in before["online_law_snapshot"]["laws"]}
    need(context.keys()==set(cy["expansion_input_keys"]) and end==set(cy["active_out_keys"]),"future exposure mismatch")
    exposure={}
    for k,label in watched.items():
        exposure[k]={"label":label,"at_entry":k in start,"carried":k in carry,"explicit":k in context,"snapshot":k in snapshot,
                     "active_after":k in end,"dormant_after":k in cy["dormant_out_keys"],
                     "feedback":[i for i,z in used.items() if any(a["key"]==k for a in z["active_native_rules"])],"later_roles":[]}
        if label=="operation":need(k in start,"target not active at start")
    n=0;candidates=[];values=L.tool_terms(after,ld.tools)
    for stage,e in enumerate(tr["relations"][j]["events"],1):
        k=e["child"];lane=e["lane"];stats["all_"+lane]+=1;participants=[]
        if lane=="expand":
            n+=1;roles=joined(e,call["events"][n-1],n,context)
            need([z["key"] for z in roles]==[kpair(z) for z in call["raw"][k].get("parent_laws",[])],"new role mismatch")
        if not set(e["parents"])&watched.keys():continue
        need(L.opens(L.parse_eq(k),values),"false future output")
        for i,key in enumerate(e["parents"]):
            if key not in watched:continue
            entry={"lane":lane,"slot":i,"event":stage,"child":k,"active_after":k in end,"source":e["source"]}
            if lane=="expand":
                explicit=roles[i]["actual_context"] is not None
                entry.update(explicit=explicit,ordinal=n)
                if watched[key]=="operation" and explicit and key in carry:participants.append(key)
            if lane=="revision":entry.update(role="edited_item" if i==0 else "rewrite_rule")
            exposure[key]["later_roles"].append(entry)
            stats[watched[key]+"_"+lane+"_slots"]+=1
        if participants:candidates.append({"ordinal":n,"child":k,"parents":participants,"active_after":k in end})
    need(n==len(call["raw"])==len(call["events"]),"new return count")
    stats["additional_reviews"]=len(tr["relations"][j]["visits"])
    stats.update("additional_"+r["action"] for r in tr["relations"][j]["visits"])
    outcome=next_meanings(p,before,after,history,tr,candidates)
    stats["operation_parent_expansions"]=len(candidates)
    stats["separated_descendants"]=sum(e["certificate"]["status"]=="SEPARATED" for e in outcome["assays"])
    for k,r in exposure.items():
        stats[r["label"]+"_active_after"]+=int(r["active_after"])
        stats[r["label"]+"_explicit"]+=int(r["explicit"])
    for group in set(watched.values()):
        stats[group+"_feedback_rows"]=len({i for r in exposure.values() if r["label"]==group for i in r["feedback"]})
    return {"counts":dict(stats),"exposure":exposure,"feedback":{str(i):z for i,z in used.items()},"descendants":outcome}
