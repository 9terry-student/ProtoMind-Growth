"""Frozen native chronology, carried premise binding, explicit repertoire and ground witnesses."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need,kpair,raw
from fkc065.ground import Ledger
from fkc074.assay import joined
from .space import Algebra,substitute,only_named,free


def active(cp):
    return {raw(z) for k in ("active_red","active_bal") for z in cp["online_theory"][k]}


def inspect(p,before,after,tr,history):
    b=p["boundary"];t=p["periods"];j=str(t)
    ld=Ledger({b:before,t:after},[b,t]);alg=Algebra(p,before,after)
    proofs=history["proofs"];old=proofs.keys()|history["extra_observations"].keys()
    rel=tr["relations"][j];cy=tr["audit"][j]["cycle"];call=tr["calls"][j];obs=tr["constructor_inputs_exact"][j]
    start=active(before);end=active(after);carry=set(cy["carried_in_keys"]);rest=set(cy["dormant_out_keys"])
    explicit={raw(z):[k,i] for k in ("red","bal") for i,z in enumerate(obs[k])}
    need(all([raw(z) for z in obs[k]]==[kpair(v) for v in call["context"][k]] for k in ("red","bal"))
         and set(explicit)==set(cy["expansion_input_keys"]) and end==set(cy["active_out_keys"])
         and list(ld.tools)==cy["tool_eids"] and not end&rest,"scope identities")
    inherited=proofs.keys()&carry&start&explicit.keys()
    need(all(0<proofs[k][0]<=b for k in inherited),"prior witness clock")
    lanes=[z["lane"] for z in rel["events"]]
    need(lanes==sorted(lanes,key=["extract","expand","revision"].index),"unexpected native order")
    pre=set(explicit)|start|carry|set(cy["dormant_in_keys"])|set(cy["base_keys"])|{e["child"] for e in rel["events"] if e["lane"]=="extract"}
    bank,live,record=alg.book(old|pre)
    record.update(history_keys=len(old),pre_expansion_additions=sorted(pre-old),old_tool_eids=list(alg.ids[:alg.k]),
                  tool_order=alg.order,evaluator_atoms=list(alg.ids),earlier_explicit_parents=len(inherited))
    stats=Counter({"reported_keys":len(old),"new_application_rows":ld.cuts[t]-ld.cuts[b],
                   "prior_explicit_parents":len(inherited),"compared_live":len(live),
                   "additional_reviews":len(rel["visits"])})
    stats.update("additional_"+v["action"] for v in rel["visits"])
    checked=[];selected=[];seen={};n=0
    for step,e in enumerate(rel["events"],1):
        stats["all_"+e["lane"]]+=1
        if e["lane"]!="expand":continue
        n+=1;key=e["child"];roles=joined(e,call["events"][n-1],n,explicit)
        need(e["parents"]==list(map(kpair,call["raw"][key].get("parent_laws",[]))),"parent role inconsistency")
        prior=[dict(r,origin=proofs[r["key"]]) for r in roles if r["key"] in inherited]
        row={"event":step,"ordinal":n,"key":key,"source":e["source"],"ordered_parents":e["parents"],
             "prior_explicit_roles":prior,"active_at_exit":key in end,"dormant_at_exit":key in rest}
        checked.append(row)
        if not prior:row["status"]="NO_CARRIED_PROOF";continue
        stats["with_prior_proof"]+=1
        a,c=V.parse_key(key)
        if a==c or not (V.is_app(a) and V.is_app(c)) or not V.tvars(a) or not V.tvars(c) or len(V.tvars(a)|V.tvars(c))!=1:
            row["status"]="NOT_UNARY_PAIR";continue
        if not only_named(a,alg.k) or not only_named(c,alg.k):
            row["status"]="NEW_TOOL";continue
        stats["eligible_unary"]+=1
        sides=(substitute(a),substitute(c));v,w=map(alg.symbol,sides)
        if v is None or w is None:row["status"]="CENSORED_SYMBOL";continue
        need(v==w,"disagreement with native proof");row["meaning_sha256"]=digest(v)
        if not free(v):row["status"]="CONSTANT";continue
        if v in bank:
            older,method,source=bank[v];row.update(status="ALREADY_REPRESENTED",old=[V.J(older),method,source]);continue
        if v in seen:row.update(status="SAME_NEW_FORM",first_ordinal=seen[v]);continue
        seen[v]=n
        if len(selected)>=p["class_cap"]:row["status"]="BEYOND_CAP";continue
        row["status"]="SELECTED"
        selected.append({"ordinal":n,"key":key,"meaning":v,"active_at_exit":key in end,"dormant_at_exit":key in rest,
                         "assessment":alg.separate(sides,bank,live,record["unknown"]),
                         "parent_slices":alg.parent_slices(e["parents"],v)})
    need(n==len(call["raw"])==len(call["events"]),"missing native expansion")
    stats.update("screen_"+r["status"] for r in checked)
    stats["new_symbolic_classes"]=len(seen)
    stats.update(alg.stats)
    hits=[x for x in selected if x["assessment"]["status"]=="SEPARATED"]
    stats.update(separated=len(hits),separated_active=sum(x["active_at_exit"] for x in hits),
                 separated_dormant=sum(x["dormant_at_exit"] for x in hits))
    stats.update("separated_slices_"+x["parent_slices"]["status"] for x in hits)
    return {"H1":bool(hits),"counts":dict(stats),"earlier_book":record,"screen":checked,"selected":selected}
