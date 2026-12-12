"""Newly available rules at a real native review. Do not feed counterfactual proofs to learning."""
from collections import Counter,defaultdict
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need,raw,kpair
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc072.assay import verify_feedback
from fkc074.assay import joined
from fkc077.assay import active
from fkc077.space import Algebra
from .access import Assay
from .checks import Independent,score
from .meaning import compare


def receipts(log,prior,t,start,end,watch):
    j=str(t);cy=log["audit"][j]["cycle"];rel=log["relations"][j]
    inputs=log["constructor_inputs_exact"][j];call=log["calls"][j]
    context={raw(z):[group,i] for group in ("red","bal") for i,z in enumerate(inputs[group])}
    carry=set(cy["carried_in_keys"])
    need(carry==start and context.keys()==set(cy["expansion_input_keys"]) and end==set(cy["active_out_keys"]),"wrong pools")
    need(all([raw(z) for z in inputs[g]]==[kpair(z) for z in call["context"][g]] for g in ("red","bal")),"raw context")
    stats=Counter();n=0;all_returns=defaultdict(list);tracked=defaultdict(list)
    for pos,ev in enumerate(rel["events"],1):
        k=ev["child"];lane=ev["lane"];stats["all_"+lane]+=1
        row={"event":pos,"lane":lane,"source":ev["source"],"key":k,"parents":ev["parents"],"applied_to":None}
        if lane=="expand":
            n+=1;roles=joined(ev,call["events"][n-1],n,context)
            need([z["key"] for z in roles]==[kpair(z) for z in call["raw"][k].get("parent_laws",[])],"changed ordered slots")
            row.update(ordinal=n,explicit=[q["role"] for q in roles if q["actual_context"] is not None])
        if lane=="revision" and ev["parents"]:
            key=ev["parents"][0]
            names=all_returns.get(key,[])
            if key not in prior and len(names)==1 and names[0]["lane"]=="expand":
                row["applied_to"]=names[0]
        for i,a in enumerate(ev["parents"]):
            if a not in watch:continue
            r={"slot":i,"position":pos,"lane":lane,"child":k,"active_after":k in end,"source":ev["source"]}
            if lane=="expand":
                r.update(explicit=i in row["explicit"],context=context.get(a),ordinal=n,
                         inherited=i in row["explicit"] and a in carry,fresh_key=k not in prior)
            if lane=="revision":r.update(role="edited_item" if i==0 else "rewrite_rule")
            tracked[a].append(r)
        all_returns[k].append(row)
    need(n==len(call["events"])==len(call["raw"]),"incomplete expansions")
    stats["additional_reviews"]=len(rel["visits"]);stats.update("additional_"+x["action"] for x in rel["visits"])
    return all_returns,tracked,stats,context


def follow(p,s,before,after,log,history,r):
    b=p["boundary"];t=p["periods"];old=history["proofs"];extra=history["extra_observations"];prior=old.keys()|extra.keys()
    start=active(before);end=active(after);watch=r["watch"];snap=after["online_law_snapshot"]
    online=list(map(raw,snap["laws"]))
    need(r["period"]==b and r["seed"]==s and digest([old,extra])==r["known_digest"] and
         set(r["active_red"]+r["balanced"])==start and r["online"]==list(map(raw,before["online_law_snapshot"]["laws"]))
         and r["tool_eids"]==snap["tool_eids"][:len(r["tool_eids"])] and
         len(online)==len(set(online)) and set(online)<={raw(u) for u in after["online_theory"]["active_red"]},"changed inputs or ordering")
    proof={k:dict(period=v[0],lane=v[1],source=v[2]) for k,v in old.items()}
    events,roles,stats,context=receipts(log,prior,t,start,end,watch)
    ld=Ledger({b:before,t:after},[b,t]);feedback=verify_feedback(ld,log,before,after,proof,closed_values(after),stats)
    used={str(i):z for i,z in feedback.items() if any(a["key"] in watch for a in z["active_native_rules"])}
    exposure={}
    for k,label in watch.items():
        ids=sorted(int(i) for i,z in used.items() if any(a["key"]==k for a in z["active_native_rules"]))
        exposure[k]={"role":label,"snapshot":k in r["online"],"at_entry":k in start,"explicit":k in context,
                     "active_after":k in end,"online_after":k in online,"feedback":ids,"slots":roles[k]}
        if label in ("specific","general"):need(k in start and k in r["online"],"unavailable diagnostic")
    alg=Algebra(p,before,after);need(alg.order==r["input_order"],"changed input ordering")
    assay=Assay(r,after,alg);independent=Independent(r);cases=[];prev=set(r["online"])
    for k in online:
        if k in prior:continue
        need(k in events,"no fresh receipt")
        row=assay.case(k);row["receipt"]=events[k][0];row["return_count"]=len(events[k])
        independent.verify(row);cases.append(row)
    stats.update(terminal_online=len(online),newly_online=len(set(online)-prev),newly_online_previously_known=len(set(online)&prior-prev),
                 first_return_keys=len(events.keys()-prior),newly_active=len(end-start))
    need(set(online)-prior=={q["key"] for q in cases} and stats["newly_online"]==len(cases)+stats["newly_online_previously_known"],"retained coverage")
    semantics=compare(assay,cases,history);scores=score(cases,r)
    return {"seed":s,"counts":dict(stats),"cases":cases,"scores":scores,"semantic_comparison":semantics,"watch":exposure,
            "matched_feedback":used,"checks":dict(assay.stats),"terminal_snapshot_digest":digest(online)}
