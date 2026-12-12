"""Detached historical-premise census: truth, exposure, order, novelty and retention."""
from collections import Counter
from functools import lru_cache

from fkc045 import verify as V
from fkc047.observe import digest
from fkc047.provenance import node_pairs,replace,transform,unify
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need,raw
from fkc057.transfer import meaning,tools
from fkc063.ancestry import observed_old,reviews
from fkc064.algebra import alias_map,expression,occurs_variable,foundational,match,independent_has,checked_application,encode
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc072.assay import verify_feedback
from .bank import inventory


def instance(pattern,target):
    q=match(pattern,target)
    need((q is not None)==independent_has(pattern,target) and (q is None or checked_application(pattern,target,q)),
         "literal-instance checkers disagree")
    return encode(q)


def is_open(term):
    return any(map(occurs_variable,term))


def tracked_output(k,a,d):
    need(not(k in a and k in d),"active/dormant intersection")
    return "active" if k in a else "dormant" if k in d else "neither"


def joined(ev,row,n,context):
    ordered=[kpair(x) for x in row["evidence"].get("parent_laws",[])]
    need(row["status"]=="PROVED" and row["ordinal"]==n and row["round"]==1 and ev["lane"]=="expand"
         and ev["parents"]==ordered and ev["source"]==row["source"] and ev["child"]==row["key"]==raw(row),
         "ordered proof receipt mismatch")
    return [{"role":i,"key":k,"actual_context":context.get(k)} for i,k in enumerate(ordered)]


def continuous(anchor,prior,current):
    return (anchor["terminal_pool"]=="active" and all(x["pool"]=="active" for x in prior)
            and current["carried"] and current["constructor"])


def eligible(lane,role,unbroken,first,open_child,true,local_direct):
    return bool(lane=="expand" and role["actual_context"] is not None and unbroken and first
                and open_child and true is True and not local_direct)


def independent_fresh(sig,old,logs,t,n,tag):
    """Exclude earlier inventories and events including first-return order independently."""
    if sig in old:return False
    for period,rel,call,cy in reviews(logs):
        if period>t:break
        names=[e["child"] for e in rel["events"] if period<t or e["lane"]=="extract"]
        names.extend(kpair(q) for group in ("red","bal") for q in call["context"][group])
        names.extend(cy["carried_in_keys"])
        if period==t:
            names.extend(e["key"] for e in call["events"][:n-1])
        else:
            names.extend(call["raw"]);names.extend(cy["active_out_keys"]);names.extend(cy["dormant_out_keys"])
        if any(tag(x)==sig for x in names):return False
    return True


def critical_window(h,context,processed,teids,known,tag):
    """Read-only mathematical opportunities; no shadow candidate is counted as discovery.

    One-step exact overlap geometry only. This is not a replay of joinability, duplicate
    precedence, gates, admission, proof success, or other operators. Preserves nulls.
    """
    c=Counter();projections=set();new=set()
    left,right=V.parse_key(h)
    small=V.size(left)<=7
    if not small:return {"lhs_size_in_native_bound":False}
    for partner in context:
        l,r=V.parse_key(partner)
        if V.size(l)>7 or (h in processed and partner in processed):continue
        c["size_and_delta_partner_keys"]+=1
        for inner,outer in ([(h,partner)] if h==partner else [(h,partner),(partner,h)]):
            li,ri=V.parse_key(inner);lo,ro=V.parse_key(outer)
            delta=1+max(V.tvars(li)|V.tvars(ri),default=-1)
            lo,ro=[transform(x,lambda v:("V",v[1]+delta)) for x in (lo,ro)]
            for path,sub in node_pairs(lo):
                if not path and inner==outer:continue
                apply=unify(li,sub)
                if apply is None:continue
                c["ordered_unifying_paths"]+=1
                x,y=apply(ro),apply(replace(lo,path,ri))
                if x==y or max(V.size(x),V.size(y))>10:continue
                oriented=V.orient(x,y)
                if oriented is None or oriented[2]<=0 or any(V.has_prim_ks(v,teids) for v in (x,y)):continue
                sig=tag(V.key(*oriented[:2]));projections.add(sig)
                if sig not in known:new.add(sig)
    return {"lhs_size_in_native_bound":True,"size_and_delta_partner_keys":c["size_and_delta_partner_keys"],
            "ordered_unifying_paths":c["ordered_unifying_paths"],"distinct_open_pre_filter_images":len(projections),
            "first_observable_images_before_joinability_and_verification":len(new)}


def assess(p,frame,previous,logs,snapshots):
    b=p["boundary"];ts=[b,*p["blocks"]];ld=Ledger(snapshots,ts)
    closed=closed_values(ld.core);values=L.tool_terms(ld.core,ld.tools)
    names=tools(ld.core,ld.tools);aliases=alias_map(names)
    tag=lru_cache(maxsize=None)(lambda k:meaning(k,names));term=lru_cache(maxsize=None)(lambda k:expression(k,aliases))
    old=observed_old(previous,snapshots[b],names,b);known=set(old)
    earlier={};when=[];first_by_form={}
    for t,rr,_,_ in reviews(previous):
        when.append(t)
        for e in rr["events"]:
            k=e["child"];w={"period":t,"lane":e["lane"],"source":e["source"]}
            earlier.setdefault(k,w);first_by_form.setdefault(tag(k),{"key":k,**w})
    need(when==list(range(4,b+1,4)),"incomplete earlier native proof chronology")
    anchors={a["child"]:a for a in frame["anchors"]}
    previous_a,previous_d,previous_e=inventory(snapshots[b])
    paths={k:[] for k in anchors};incidences=[];rewrites=[];outputs={};actual=[];feedback=[];certified=[]
    for k,a in anchors.items():
        need(k in earlier and earlier[k]["period"]==a["birth_review"] and tag(k) in old
             and tracked_output(k,previous_a,previous_d)==a["terminal_pool"]
             and (k in previous_e)==a["terminal_stored_in_extractor"] and L.opens(equation(k),values),
             "prior anchor is not the exact frozen frame")
    C=Counter(anchors=len(anchors),terminal_active_anchors=len(previous_a&anchors.keys()),
              earlier_distinct_observed_forms=len(known),earlier_distinct_proved_forms=len(first_by_form))
    census={}; base=foundational(values,aliases)
    for day,t,prev in zip(logs,p["blocks"],ts[:-1],strict=True):
        q=str(t);cp=snapshots[t];c=Counter();cy=day["audit"][q]["cycle"]
        rel=day["relations"][q];events=rel["events"];call=day["calls"][q];ctx=call["context"]
        cert=verify_feedback(ld,day,snapshots[prev],cp,earlier,closed,c)
        active,dormant,extractor=inventory(cp)
        carried=set(cy["carried_in_keys"]);raws=set(call["raw"])
        context={kpair(g):[group,i] for group in ("red","bal") for i,g in enumerate(ctx[group])}
        processed={"==".join(z) for z in ctx["kwargs"]["delta_processed_keys"]}
        need(len(context)==len(ctx["red"])+len(ctx["bal"]) and context.keys()==set(cy["expansion_input_keys"])
             and carried==previous_a and active==set(cy["active_out_keys"]) and dormant==set(cy["dormant_out_keys"])
             and set(cy["dormant_in_keys"])==previous_d and ctx["kwargs"]["max_rounds"]==1,
             "active continuity or exact expansion inventory failure")
        need(set(e["key"] for e in call["events"])==raws and len(raws)==len(call["events"])==call["status"]["proved"],
             "successful expansion coverage differs")
        c.update(reviews=1,constructor_inputs=len(context),constructor_delta_inputs=len(context.keys()-processed),
                 successful_expansions=len(raws),native_proof_events=len(events),
                 scheduled_reassessments=len(rel["visits"]))
        for visit in rel["visits"]:c["scheduled_"+visit["action"]]+=1
        for i,r in cert.items():
            for rule in r["active_native_rules"]:
                k=rule["key"]
                feedback.append((t,k,r["app_period"],i))
                if k not in anchors:continue
                indices=[j for j,u in enumerate(r["rewrite_steps"]) if u==rule["law_idx"]]
                need(indices and k in previous_a and rule["actual_earlier_open_proof"]==earlier[k],
                     "previous exact premise missing from feedback")
                rec={"anchor":k,"indices":indices,"at_review":t,"continuous_from_entry":anchors[k]["terminal_pool"]=="active"
                     and all(x["pool"]=="active" for x in paths[k]),"receipt":r}
                rewrites.append(rec);c["verified_anchor_application_incidences"]+=1
                c["anchor_"+r["resolution_kind"]]+=1
                c["anchor_rhs_also_uses_outer"]=c["anchor_rhs_also_uses_outer"]+int(r["rewritten_path_also_uses_outer_exact_pair"])
        updates={};dat={}
        for k,a in anchors.items():
            z={"review":t,"carried":k in carried,"constructor":k in context,"column":context.get(k),
               "delta_new":k in context and k not in processed,"base":k in cy["base_keys"],"raw_expansion":k in raws,
               "pool":tracked_output(k,active,dormant),"proved_in_extractor":k in extractor}
            z["continuous_active_input"]=continuous(a,paths[k],z)
            dat[k]=z
            for lab in ("carried","constructor","continuous_active_input","delta_new","raw_expansion","proved_in_extractor"):
                c["anchor_reviews_"+lab]+=int(z[lab])
            c["anchor_outputs_"+z["pool"]]+=1
        previous_a,previous_d=active,dormant
        outputs[t]=(active,dormant)
        phase="extract";m=0;entered=False;post=False
        def admit():
            known.update(map(tag,context));known.update(map(tag,carried))
            for k,z in dat.items():
                if z["constructor"]:
                    z["critical_pair_geometry"]=critical_window(k,context,processed,ctx["tools"],known,tag)
        for n,e in enumerate(events,1):
            lane=e["lane"];k=e["child"];sig=tag(k)
            need(lane in ("extract","expand","revision"),"unknown proof lane")
            if lane!="extract" and not entered:
                admit();entered=True
            if lane=="revision" and not post:
                known.update(map(tag,raws));post=True
            if lane=="extract":need(not entered,"out of order extraction")
            slots=[{"role":i,"key":z,"actual_context":None} for i,z in enumerate(e["parents"])]
            if lane=="expand":
                need(not post,"late expansion after revision")
                m+=1;ev=call["events"][m-1];slots=joined(e,ev,m,context)
            fresh=sig not in known;known.add(sig)
            c["first_observed_"+lane]+=int(fresh)
            actual.append((t,n,lane,e["parents"]))
            w={"period":t,"lane":lane,"source":e["source"]}
            earlier.setdefault(k,w);updates.setdefault(sig,{"key":k,**w})
            for role in slots:
                h=role["key"]
                if h not in anchors:continue
                a=anchors[h];unbroken=dat[h]["continuous_active_input"];op=is_open(term(k))
                if lane=="expand":
                    need(independent_fresh(sig,old,logs,t,m,tag)==fresh,"independent first-observation ledger mismatch")
                try:
                    true=L.opens(equation(k),values)
                    need(true,"an actual parent-linked conclusion is not a pure S/K identity")
                except (AssertionError,RecursionError):
                    c["unresolved_child_normalization"]+=1;true=None
                direct=[]
                for g in dict.fromkeys([h,*a["producers"]]):
                    witness=instance(term(g),term(k))
                    if witness is not None:direct.append({"key":g,"witness":witness})
                qualifies=eligible(lane,role,unbroken,fresh,op,true,direct)
                others=[]
                for g in [*first_by_form.values(),*base]:
                    form=g["term"] if "term" in g else term(g["key"])
                    if not is_open(form):continue
                    sub=instance(form,term(k))
                    if sub is not None:others.append({**{a:b for a,b in g.items() if a!="term"},"witness":sub})
                rec={"anchor":h,"entry_pool":a["terminal_pool"],"period":t,"relation_ordinal":n,
                     "constructor_ordinal":m if lane=="expand" else None,"slot":role,"ordered_proof":e,
                     "child":k,"continuous_premise_input":unbroken,"first_observed":fresh,"open":op,
                     "independently_true":true,"literal_from_anchor_or_producers":direct,
                     "literal_from_older_open_or_foundation":others,"H1":qualifies,
                     "H1_beyond_all_older_single_open_instances":qualifies and not others}
                incidences.append(rec);c["anchor_premise_slots_"+lane]+=1
                c["anchor_premise_slots_total"]+=1;c["H1_slots"]+=int(qualifies)
                if qualifies:certified.append(rec)
        if not entered:admit()
        need(m==len(call["events"]),"unmatched constructor proof")
        for k,z in dat.items():
            z["premise_slots"]=[[n,i] for n,e in enumerate(events,1) for i,u in enumerate(e["parents"]) if u==k]
            paths[k].append(z)
        first_by_form.update({s:u for s,u in updates.items() if s not in first_by_form})
        for arr in (raws,active,dormant):known.update(map(tag,arr))
        census[t]=dict(c);C.update(c)
    for z in incidences:
        k=z["child"];start=z["period"];ix=z["relation_ordinal"]
        z["child_output_by_review"]=[[t,tracked_output(k,*outputs[t])] for t in p["blocks"] if t>=start]
        z["child_later_direct_uses"]=[[t,n,lane,j] for t,n,lane,parents in actual if (t,n)>(start,ix)
                                     for j,g in enumerate(parents) if k==g]
        z["child_later_application_rows"]=[[a,i] for t,g,a,i in feedback if g==k and a>start]
    for k in ("anchor_premise_slots_total","anchor_premise_slots_expand","anchor_premise_slots_extract","anchor_premise_slots_revision",
              "verified_anchor_application_incidences","anchor_cached_shortcut","anchor_uncached_rewrite_exec",
              "anchor_rhs_also_uses_outer","feedback_independent_normalization_unresolved","unresolved_child_normalization",
              "H1_slots","first_observed_extract","first_observed_expand","first_observed_revision"):
        C[k]+=0
    C.update(H1_distinct_anchors=len({r["anchor"] for r in certified}),
             H1_distinct_conclusions=len({tag(r["child"]) for r in certified}),
             H1_stricter_anchors=len({r["anchor"] for r in certified if r["H1_beyond_all_older_single_open_instances"]}),
             H1_active_at_terminal=len({tag(r["child"]) for r in certified if r["child_output_by_review"][-1][1]=="active"}),
             anchors_used_in_any_proof=len({r["anchor"] for r in incidences}),
             anchors_used_in_expansion=len({r["anchor"] for r in incidences if r["ordered_proof"]["lane"]=="expand"}),
             anchors_used_in_application=len({r["anchor"] for r in rewrites}),
             anchors_admitted=len({k for k,v in paths.items() if any(q["constructor"] for q in v)}),
             anchors_still_active=sum(k in previous_a for k in anchors))
    need(C["anchor_premise_slots_total"]==sum(len(z["premise_slots"]) for v in paths.values() for z in v)
         and C["H1_slots"]==len(certified),"proof or status accounting error")
    return {"scope":dict(C),"review_census":census,"anchor_paths":paths,"anchor_premise_slots":incidences,
            "anchor_applications":rewrites,"entry_frame_sha256":digest(frame),"verified_cache_prefix_cuts":ld.cuts,
            "exact_native_application_tape_sha256":digest(ld.rows)}
