"""No intervention: watch separately earlier schemas and all new one-hole identity proofs."""
from collections import Counter,defaultdict
from fkc045 import verify as V
from fkc053.verify import raw,need,kpair
from fkc053 import lambda_check as L
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc072.assay import verify_feedback
from fkc074.assay import joined
from fkc077.assay import active
from fkc077.space import X
from .checks import matches
from .schema import Archive


def literal(k):
    a,b=V.parse_key(k)
    if b!=X or not V.is_app(a) or V.tvars(a)!={0}:return None
    def occurrences(t):
        if V.is_app(t):return occurrences(t[0])+occurrences(t[1])
        return int(t==X)
    if occurrences(a)==1:return a


def candidates(r):
    return {q["rule"] for q in r["families"]["all_spellings"] if q["first_distinction"]}


def tabulate(f,rec):
    watched=f["watched"];ws=set(watched);fdb=f["selected_feedback"]
    need(ws==candidates(rec),"watch list changed")
    c=Counter();covered=set();unseen=set();uses=set();parents=set()
    for k,r in watched.items():
        c["watched"]+=1
        for name in ("at_entry","carried","explicit","snapshot","active_after","dormant_after"):
            c["watch_"+name]+=int(r[name])
        ids=sorted(int(i) for i,z in fdb.items() if any(a["key"]==k for a in z["active_native_rules"]))
        need(ids==r["feedback"] and (not ids or r["snapshot"] and r["at_entry"]),"feedback without rule")
        uses.update(ids)
        if ids:c["watched_with_feedback"]+=1
        for hit in r["roles"]:
            c["watch_"+hit["lane"]+"_slots"]+=1
            if hit["lane"]=="expand" and hit["explicit"] and r["at_entry"] and r["carried"] and r["explicit"]:
                parents.add(hit["event"]);c["watched_inherited_slots"]+=1
            if hit["lane"]=="revision":c["watch_"+hit["role"]]+=1
    need(uses==set(map(int,fdb)),"extra native feedback")
    c["watch_feedback_rows"]=len(uses);c["watched_inherited_expansions"]=len(parents)
    for q in f["new_keys"]:
        k=q["key"];a=literal(k);sub=q["matches"]
        need(a is not None and k not in unseen and all(matches(r,a,z) for r,z in sub.items()),"invalid new occurrence")
        verified={r for r in sub if f["schema_information"][r]["general_verified"]}
        need(verified==set(q["verified"]) and all(f["schema_information"][r]["active"] for r in sub),"unverified generality")
        unseen.add(k);covered.update(verified)
        c["new_literal_keys"]+=1
        c["new_"+q["lane"]]+=1
        c["new_covered"]+=int(bool(verified))
        c["new_unresolved"]+=int(bool(sub) and not verified)
        c["new_covered_by_watch"]+=int(bool(verified&ws))
        c["new_active"]+=int(q["active_after"]);c["new_covered_active"]+=int(q["active_after"] and bool(verified))
        need(all(i[0]>q["event"] for i in q["later_expansion_slots"]),"not a later use")
        c["new_with_later_slots"]+=int(bool(q["later_expansion_slots"]))
        c["covered_with_later_slots"]+=int(bool(q["later_expansion_slots"]) and bool(verified))
    c["distinct_covering_rules"]=len(covered)
    return dict(c)


def follow(p,s,before,after,tr,history,rec):
    t=p["periods"];b=p["boundary"];j=str(t);ld=Ledger({b:before,t:after},[b,t]);stats=Counter()
    proof={k:dict(period=v[0],lane=v[1],source=v[2]) for k,v in history["proofs"].items()}
    earlier=proof.keys()|history["extra_observations"].keys()
    watched=candidates(rec);need(watched<=proof.keys(),"missing target chronology")
    feedback=verify_feedback(ld,tr,before,after,proof,closed_values(after),stats)
    used={str(i):z for i,z in feedback.items() if any(a["key"] in watched for a in z["active_native_rules"])}
    inputs=tr["constructor_inputs_exact"][j];call=tr["calls"][j];cy=tr["audit"][j]["cycle"];rel=tr["relations"][j]
    context={raw(z):[group,i] for group in ("red","bal") for i,z in enumerate(inputs[group])}
    start=active(before);end=active(after);carry=set(cy["carried_in_keys"])
    snapshot={raw(z) for z in before["online_law_snapshot"]["laws"]}
    need(context.keys()==set(cy["expansion_input_keys"]) and end==set(cy["active_out_keys"]) and
         rec["seed"]==s and rec["period"]+4==b,"future exposure mismatch")
    exposure={}
    for k in sorted(watched):
        exposure[k]={"origin":proof[k],"at_entry":k in start,"carried":k in carry,"explicit":k in context,"snapshot":k in snapshot,
                     "active_after":k in end,"dormant_after":k in cy["dormant_out_keys"],
                     "feedback":sorted(int(i) for i,z in used.items() if any(a["key"]==k for a in z["active_native_rules"])),"roles":[]}
    n=0;uses=defaultdict(list);values=L.tool_terms(after,ld.tools)
    for pos,ev in enumerate(rel["events"],1):
        k=ev["child"];lane=ev["lane"];stats["all_"+lane]+=1
        if lane=="expand":
            n+=1;roles=joined(ev,call["events"][n-1],n,context)
            need([z["key"] for z in roles]==[kpair(z) for z in call["raw"][k].get("parent_laws",[])],"new role mismatch")
            for z in roles:
                if z["actual_context"] is not None:uses[z["key"]].append([pos,n,z["role"],k])
        if not set(ev["parents"])&watched:continue
        need(L.opens(L.parse_eq(k),values),"false future output")
        for i,key in enumerate(ev["parents"]):
            if key not in watched:continue
            entry={"lane":lane,"slot":i,"event":pos,"child":k,"active_after":k in end,"source":ev["source"]}
            if lane=="expand":entry.update(explicit=roles[i]["actual_context"] is not None,ordinal=n)
            if lane=="revision":entry.update(role="edited_item" if i==0 else "rewrite_rule")
            exposure[key]["roles"].append(entry)
    need(n==len(call["raw"])==len(call["events"]),"new return count")
    stats["additional_reviews"]=len(rel["visits"]);stats.update("additional_"+r["action"] for r in rel["visits"])
    book=Archive(p,before,history);seen=set();cases=[]
    for pos,ev in enumerate(rel["events"],1):
        k=ev["child"];a=literal(k)
        if a is None:continue
        stats["literal_events"]+=1
        if k in earlier or k in seen:continue
        seen.add(k);need(L.opens(L.parse_eq(k),values),"false new unary proof")
        rules=book.checked(a);all_matches=dict(book.query(a,False))
        cases.append({"event":pos,"key":k,"lane":ev["lane"],"source":ev["source"],"verified":rules,"matches":all_matches,
                      "active_after":k in end,"base":k in cy["base_keys"],"explicit":k in context,"carried":k in carry,
                      "later_expansion_slots":[r for r in uses.get(k,[]) if r[0]>pos]})
    f={"seed":s,"counts":dict(stats),"watched":exposure,"selected_feedback":used,"new_keys":cases,"schema_information":book.forms,
       "entry_schema_count":len(book.active_rules)}
    f["observations"]=tabulate(f,rec)
    return f
