"""Transfer exact past negative points through witnessed genuine new compositions."""
from collections import Counter,defaultdict
from functools import lru_cache

from fkc046 import verify as H
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import equation,kpair,need
from fkc057.transfer import meaning,tools
from fkc059.construct import Arena,X,body,j,open_x,tup
from protomind_core.verifier import VerifyStatus,db_normalize


def evidence(banks):
    out=[];recorded=[]
    b=banks["fkc061"];laws={(q["source_scope"],q["old_proof"]):q["source_law"] for q in b["detached"]["prospective_law_attempts"]}
    for i,c in enumerate(b["verified_matched_comparators"]):
        if c["independent_verdict"]!="REFUTED":continue
        recorded.append(c["target_key"])
        if c["closed_counterexample_if_any"] is None:continue
        law=laws[c["source_scope"],c["old_proof"]];guard=c["target_action"]
        known=c["target_equation"]
        out.append({"registry":"fkc061","slot":[i],"schema":law,"previous_scope_action":guard,
                    "previous_failure_equation":known,"previous_counterexample":c["closed_counterexample_if_any"]})
    for i,q in enumerate(banks["fkc059"]["detached_search"]["sources"]):
        law=equation(q["key"])
        for u,c in enumerate(q["cases"]):
            if c["reversed_verdict"]!="REFUTED":continue
            recorded.append(kpair(c["reversed_equation"]))
            if c["reversed_closed_counterexample"] is None:continue
            a,b=c["ordered_actions"];scope=[b,[a,["V",0]]]
            out.append({"registry":"fkc059","slot":[i,u],"schema":law,"previous_scope_action":scope,
                       "previous_failure_equation":c["reversed_equation"],"previous_counterexample":c["reversed_closed_counterexample"]})
    return out,recorded


def bank(world,banks,p):
    records,previous=evidence(banks);sources=Counter();seen=set();selected=[]
    order=lambda x:(0 if x["registry"]=="fkc061" else 1,kpair(x["schema"]),blob(x["previous_scope_action"]),
                   x["previous_counterexample"]["tool"],x["slot"])
    for row in sorted(records,key=order):
        rid=kpair(row["schema"])
        if sources[rid]>=p["per_schema_limit"]:continue
        expr=tup(row["schema"]);h=tup(row["previous_scope_action"]);w=row["previous_counterexample"]
        u=body((h,),w["tool"])[0];v=world.nf(u)
        need(v is not None and body(expr,h)==tup(row["previous_failure_equation"]),"changed historical failed scope")
        q=body(expr,u);a,b=map(world.nf,q)
        need(a is not None and b is not None and a!=b and w["normal_form_hashes"]==[digest(a),digest(b)],
             "previous closed counterexample cannot be reproduced")
        k=(rid,digest(v))
        if k in seen:continue
        sources[rid]+=1;seen.add(k)
        selected.append({**row,"failed_point_digest":digest(v),"bank_id":digest([row,k])})
        if len(selected)==p["bank_limit"]:break
    return selected,previous,len(records)


def closure(core,p):
    primitive=H.ledger_for({},[0,1]);pairs=core["id_pair"];stats={}
    @lru_cache(maxsize=18000)
    def compile(i):
        if i<2:return primitive[i]
        node=pairs[i]
        if node is None or len(node)!=2 or any(x<0 or x>=i for x in node):return None
        a,b=map(compile,node)
        if a is None or b is None:return None
        st,t=db_normalize(("a",a,b),max_steps=p["max_db_steps"],max_depth=p["max_db_depth"],
                          max_ops=p["max_db_ops"],stats=stats)
        return t if st==VerifyStatus.PROVED else None
    return compile,stats


def next_outer(origin,core,ids,p):
    old=origin["app_cache"];new=core["app_cache"]
    need(new[:len(old)]==old,"observed prefix changed")
    idx={i:t for t,i in enumerate(ids)};join=defaultdict(dict);count=0
    for t,row in enumerate(new):
        a,b,z=row
        if a not in idx or z is None:continue
        if t>=len(old):
            count+=1
            element=list(join.get(b,{}).values())[:p["inner_head_limit"]]
            yield ({"ordinal":t,"row":row,"tool":idx[a]},element)
            if count==p["fresh_outer_limit"]:break
        join[z].setdefault(idx[a],{"ordinal":t,"row":row,"tool":idx[a]})


def construct(origin,core,ids,banks,known,p):
    w=Arena(core,ids,p);ks=tools(core,ids)
    knowledge,older,n=bank(w,banks,p)
    pred=set(known)|{meaning(k,ks) for k in older}
    get,stats=closure(core,p)
    old_at=defaultdict(list)
    for q in knowledge:old_at[q["failed_point_digest"]].append(q)
    matches={};counts=Counter();nonhit=[];action_map={}
    for t in range(len(ids)):
        v=w.nf((t,X))
        if v is None:counts["unresolved_single_scope_actions"]+=1
        else:action_map[v]=t
    omit=set(action_map)|{("v",0)}
    for outer,inner in next_outer(origin,core,ids,p):
        counts["actual_new_outer_applications"]+=1
        if not inner or not knowledge:continue
        try:value=get(outer["row"][2])
        except RecursionError:value=None
        if value is None:
            counts["unresolved_actual_closed_output"]+=1
            continue
        failed_point=digest(value);f=outer["tool"]
        for inner_role in inner:
            g=inner_role["tool"]
            if g==f:continue
            counts["chronological_two_distinct_head_paths"]+=1
            guard=(f,(g,X));u=w.nf(guard)
            if u is None:
                counts["unresolved_new_domain_action"]+=1
                continue
            if u in omit or not open_x(u) or counts.get("unresolved_single_scope_actions",0):
                counts["identical_single_identity_constant_or_unresolved_scope"]+=1
                continue
            if failed_point not in old_at:
                if len(nonhit)<32:nonhit.append((outer,inner_role,guard,failed_point))
                continue
            counts["old_failed_points_reached_by_path"]+=1
            for b in old_at[failed_point]:
                if w.nf(tup(b["previous_scope_action"]))==u:
                    counts["same_earlier_failure_scope"]+=1
                    continue
                target=j(body(tup(b["schema"]),guard));key=kpair(target);m=meaning(key,ks)
                if m in pred:
                    counts["known_failed_scope_excluded"]+=1
                    continue
                if m in matches:
                    counts["duplicate_new_failure_certificate"]+=1
                    continue
                matches[m]={"new_action":j(guard),"new_scope_equation":target,"new_scope_key":key,
                            "new_action_meaning_sha256":digest(u),"outer":outer,"inner":inner_role,
                            "actual_new_closed_argument_eid":inner_role["row"][1],"failed_point_semantic_sha256":failed_point,
                            "prior_counterexample":b["bank_id"],
                            "rule":"KNOWN_CLOSED_DISEQUALITY_SUBSTITUTED_ALONG_OBSERVED_COMPOSITION"}
    controls=[]
    for b in knowledge:
        for outer,inner,action,point in nonhit:
            target=j(body(tup(b["schema"]),action));k=kpair(target);m=meaning(k,ks)
            if m in pred or m in matches:continue
            controls.append({"prior_schema_bank_id":b["bank_id"],"other_closed_point_sha256":point,
                             "new_action":j(action),"new_scope_equation":target,"new_scope_key":k,"outer":outer,"inner":inner})
            break
    counts["new_proposed_negative_forms"]=len(matches)
    counts["fresh_nonmatching_controls"]=len(controls)
    return {"bank":knowledge,"earlier_closed_negative_receipts":n,"detached_counts":dict(counts),
            "exact_witness_transfers":list(matches.values()),"controls":controls,
            "direct_evaluation_of_new_candidate_sides":0,"closure_decode_stats":stats}
