"""Link unopened autonomous proofs to the frozen comparison universe without changing learning."""
from collections import Counter,defaultdict
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import raw,need,kpair
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc072.assay import verify_feedback
from fkc074.assay import joined
from fkc077.assay import active
from fkc077.space import Algebra
from fkc077.retrospective.splits import reverse
from .checks import census,UNCERTAIN
from .graph import extract,exact_factor


def pack(x):
    return tuple(map(pack,x)) if isinstance(x,list) else x


def group(i,j,known,universe,old_d,old_e):
    if (i,j) in known:return "RECORDED"
    if (i,j) in universe:
        row=universe[i,j]
        need(row[4]!="DIFFERENT","a concretely false pre-registered pair has a native proof")
        if row[4] in UNCERTAIN:return "PREVIOUSLY_CENSORED"
        need(row[4]=="IDENTITY","unclassified forecast")
        return "MOTIF_IDENTITY" if row[2] else "CONTROL_IDENTITY"
    if i in old_d and j in old_e:return "INACTIVE_ENDPOINT"
    if i in old_d:return "UNSEEN_ENCODER"
    if j in old_e:return "UNSEEN_DECODER"
    return "BOTH_UNSEEN"


def follow(p,s,before,after,tr,history,rec):
    t=p["periods"];b=p["boundary"];j=str(t);ld=Ledger({b:before,t:after},[b,t]);stats=Counter()
    proof={k:dict(period=v[0],lane=v[1],source=v[2]) for k,v in history["proofs"].items()}
    verify_feedback(ld,tr,before,after,proof,closed_values(after),stats)
    inputs=tr["constructor_inputs_exact"][j];call=tr["calls"][j];cy=tr["audit"][j]["cycle"];rel=tr["relations"][j]
    context={raw(z):[group,i] for group in ("red","bal") for i,z in enumerate(inputs[group])}
    start=active(before);end=active(after);carry=set(cy["carried_in_keys"]);inherited=carry&start&proof.keys()&context.keys()
    need(set(context)==set(cy["expansion_input_keys"]) and end==set(cy["active_out_keys"])
         and rec["seed"]==s and rec["period"]==b,"wrong new exposure")
    a=Algebra(p,before,after);n=0;uses=defaultdict(list);roles={}
    tape=rel["events"]
    for pos,ev in enumerate(tape,1):
        stats["all_"+ev["lane"]]+=1
        if ev["lane"]!="expand":continue
        n+=1;ordered=joined(ev,call["events"][n-1],n,context)
        need([y["key"] for y in ordered]==[kpair(x) for x in call["raw"][ev["child"]].get("parent_laws",[])],"ordered premise mismatch")
        roles[pos]=[doc for doc in ordered if doc["key"] in inherited and doc["actual_context"] is not None]
        for item in ordered:
            if item["actual_context"] is not None:uses[item["key"]].append([pos,n,item["role"],ev["child"]])
    need(n==len(call["events"])==len(call["raw"]),"incomplete new expansion ledger")
    stats["additional_reviews"]=len(rel["visits"]);stats.update("additional_"+z["action"] for z in rel["visits"])
    forms={pack(u):idx for idx,u in enumerate(rec["forms"])}
    need(len(forms)==len(rec["forms"]),"ambiguous old form")
    known={(i,j) for i,j,*_ in rec["known"]};held={(i,j) for i,j,*_ in rec["active"]}
    old_d={i for i,j in known};old_e={j for i,j in known}
    d0,e0,links=census(held);universe={(z[0],z[1]):z for z in rec["rows"]}
    def old_edges(k):
        out=[]
        for _,d,e in extract({k}):
            pair=exact_factor(a,d,e)
            if pair:
                idx=tuple(forms.get(x) for x in pair)
                if idx in held:out.append(idx)
        return out
    seen={};cases=[];unknown=[];counts=Counter();proper=Counter()
    for pos,ev in enumerate(tape,1):
        k=ev["child"]
        for _,d,e in extract({k}):
            stats["future_cuts"]+=1;pair=exact_factor(a,d,e)
            if not pair:unknown.append([pos,k,V.J(d),V.J(e),"unknown factor"]);continue
            kind,witness=reverse(a,d,e)
            i,l=(forms.get(u) for u in pair)
            tag=group(i,l,known,universe,old_d,old_e)
            linked=set()
            for aa,cc in links.get((i,l),()):linked.update([(i,aa),(cc,aa),(cc,l)])
            direct=[]
            for parent in roles.get(pos,[]):
                hit=[r for r in old_edges(parent["key"]) if r in linked]
                if hit:direct.append([parent,hit])
            row={"event":pos,"key":k,"lane":ev["lane"],"source":ev["source"],"was_observed_key":k in proof or k in history["extra_observations"],
                 "D":V.J(d),"E":V.J(e),"ids":[i,l],"forms":list(map(digest,pair)),"category":tag,"proper_check":kind,
                 "proper_witness":witness,"active_after":k in end,"in_context":k in context,"actual_old_link_parents":direct,
                 "later_expansion_slots":[r for r in uses.get(k,[]) if r[0]>pos],
                 "active_old_D":i in d0,"active_old_E":l in e0,"active_old_edge":(i,l) in held}
            if (i,l) in universe:row["forecast"]=universe[i,l]
            if pair not in seen:
                seen[pair]=len(cases);counts[tag]+=1
            row["first_case_index"]=seen[pair]
            cases.append(row)
    need(len({tuple(q["forms"]) for q in cases})==len(seen),"future factor digest collision")
    first=[];seen_ok=set()
    for idx,r in enumerate(cases):
        u=tuple(r["forms"])
        if r["proper_check"]=="PROPER" and u not in seen_ok:
            proper[r["category"]]+=1;first.append(idx);seen_ok.add(u)
    labels={"MOTIF_IDENTITY","CONTROL_IDENTITY"}
    shots=[z for z in cases if z["category"] in labels and z["proper_check"]=="PROPER"]
    for r in shots:need(not r["was_observed_key"] and r["forecast"][4]=="IDENTITY","previously known or unresolved match")
    return {"seed":s,"counts":dict(stats),"categories":dict(counts),"proper_categories":dict(proper),"first_proper_indices":first,
            "factor_unknowns":unknown,"cases":cases,"comparison_stats":dict(a.stats),
            "forecast_observed":sum(v for k,v in proper.items() if k in labels),
            "motif_observed":proper["MOTIF_IDENTITY"],"motif_with_direct_old_link":sum(bool(z["actual_old_link_parents"]) for z in shots),
            "motif_with_later_same_review_use":sum(z["category"]=="MOTIF_IDENTITY" and bool(z["later_expansion_slots"]) for z in shots)}
