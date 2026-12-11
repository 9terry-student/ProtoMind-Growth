"""Actual reinvestment of a previously grounded law, assessed after the native run."""
from collections import Counter
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need
from fkc056.counterfactual import row_key
from fkc057.transfer import tools as tool_keys
from fkc063.ancestry import reviews
from fkc064.algebra import foundational,independent_has,match
from fkc064.census import track
from fkc065.assay import assess as ground_assay
from fkc065.ground import unary


def inspect(prior,logs,origin,bank,keys,p):
    book,aliases,tag,term=track(prior,logs,origin,keys,p)
    roots={tag(x["law"]["key"]):x for x in bank}
    need(len(roots)==len(bank),"duplicate independently grounded anchor")
    initial={tag(row_key(r)) for k in ("active_red","active_bal") for r in origin["online_theory"][k]}
    for x in bank:
        need(x["law"]["period"]<x["new_future_grounding"]["reveal_period"]<=p["boundary"],
             "anchored certificate did not precede this experiment")
    scope=Counter(original_grounded_anchors=len(roots),anchors_active_at_entry=len(roots.keys()&initial))
    for row in book["review_census"].values():
        scope.update(row)
    known=set()
    def add(k):
        known.add(tag(k))
    def nonproof(call,cy):
        if call:
            for r in call["raw"]:
                add(r)
            for b in ("red","bal"):
                for r in call["context"][b]:
                    add(kpair(r))
        if cy:
            for group in ("carried_in_keys","active_out_keys","dormant_out_keys","expansion_input_keys"):
                for r in cy.get(group,[]):
                    add(r)
    for period,r,call,cy in reviews(prior):
        for event in r["events"]:
            add(event["child"])
        nonproof(call,cy)
    for box in ("active_red","active_bal","dormant_red","dormant_bal"):
        for z in origin["online_theory"][box]:
            add(row_key(z))
    need(all(k in known for k in roots),"verifier anchor is not in the prior actual native observations")
    reached=set();used=set();candidates={};counts_by_review={}
    for t,rg,call,cy in reviews(logs):
        ct=Counter();counts_by_review[str(t)]=ct
        incoming=set(cy["carried_in_keys"]); exposed={kpair(z) for group in ("red","bal") for z in call["context"][group]}
        usable=incoming&exposed
        avail={tag(z) for z in usable}&set(roots)
        reached.update(avail)
        ct["distinct_grounded_anchors_eligible_this_review"]=len(avail)
        ct["distinct_grounded_anchors_carried_this_review"]=len({tag(z) for z in incoming}&set(roots))
        active={tag(z) for z in cy["active_out_keys"]}
        for event in rg["events"]:
            if event["lane"]=="extract":
                add(event["child"])
        for k in exposed:
            add(k)
        own_birth=0
        for e in call["events"]:
            tag_e=tag(e["key"])
            ps=[kpair(z) for z in e["evidence"].get("parent_laws",[])]
            actual=[(i,k,tag(k)) for i,k in enumerate(ps) if k in usable and tag(k) in roots]
            used.update(a for _,_,a in actual)
            ct["actual_grounded_anchor_parent_incidences"]+=len(actual)
            ct["native_expansions_using_grounded_anchor"]+=bool(actual)
            if tag_e in known:
                continue
            add(e["key"]);own_birth+=1
            if not actual:
                continue
            ct["first_native_expansions_using_grounded_anchor"]+=1
            if tag_e in active:
                ct["first_anchored_expansions_active_at_birth"]+=1
            if t==p["periods"]:
                ct["first_anchored_expansions_at_final_right_censored"]+=1
            q=book["generalizers"].get(tag_e)
            if not q or q["lane"]!="expand" or q["period"]!=t or q["ordinal"]!=e["ordinal"]:
                continue
            ct["candidate_anchor_children_active_and_open"]+=1
            if unary(q["key"]) is None:
                ct["anchor_children_outside_ground_scope"]+=1
                continue
            candidates[tag_e]={"child":q,"ordered_parents":ps,"actual_anchors":[
              {"provided_parent_key":k,"parent_role_index":i,"anchor_certificate":roots[a]} for i,k,a in actual]}
        need(own_birth==book["review_census"][str(t)].get("first_expand",0),
             "independent authentic first expansion pass disagrees")
        nonproof(call,cy)
        for event in rg["events"]:
            add(event["child"])
        scope.update(ct)
    scope["distinct_grounded_anchors_ever_eligible"]=len(reached)
    scope["distinct_grounded_anchors_actually_used"]=len(used)
    return scope,counts_by_review,candidates,book,aliases,tag,term


def assess(prior,logs,snapshots,p,bank):
    origin=snapshots[p["boundary"]]; terminal=snapshots[p["periods"]]
    ids=terminal["online_theory"]["teids"]; keys=tool_keys(terminal,ids)
    scope,steps,candidates,book,aliases,tag,term=inspect(prior,logs,origin,bank,keys,p)
    values=L.tool_terms(terminal,ids)
    pures=tuple(x["term"] for x in foundational(values,aliases))
    admissible={}; excluded=[]
    for k,car in candidates.items():
        q=car["child"]; s=term(q["key"])
        older=tuple((y["key"],term(y["key"])) for y in book["old_bank"][q["period"]])
        h=next((key for key,f in older if match(f,s) is not None),None)
        if h is not None or any(match(r,s) is not None for r in pures):
            scope["anchored_child_already_in_old_one_law_scope"]+=1
            if len(excluded)<3:
                excluded.append({"child":q["key"],"old_direct_schema":h or "foundational axiom"})
            continue
        admissible[k]=(car,older)
    scope["nontrivial_first_active_anchored_children"]=len(admissible)
    positives=[]
    if admissible:
        tested=ground_assay(prior,logs,snapshots,p)
        total=len(tested["certificates"])
        for proposal in tested["certificates"]:
            target=tag(proposal["law"]["key"])
            if target not in admissible:
                continue
            car,older=admissible[target]
            q=car["child"];h=term(q["key"]);p0=proposal["law"]
            need(p0["period"]==q["period"] and p0["source"]==q["source"] and p0["ordinal"]==q["ordinal"],
                 "anchored child differs from independently verified experience-grounded law")
            need(all(not independent_has(f,h) for _,f in older) and all(not independent_has(f,h) for f in pures),
                 "independent matcher found an older literal single-law schema")
            r,c,cy=next((r,c,cy) for t,r,c,cy in reviews(logs) if t==q["period"])
            native,=(a for a in c["events"] if a["ordinal"]==q["ordinal"])
            ps=[kpair(z) for z in native["evidence"].get("parent_laws",[])]
            ctx={kpair(z) for group in ("red","bal") for z in c["context"][group]}
            need(ps==car["ordered_parents"] and native["key"]==q["key"] and native["source"]==q["source"],
                 "anchored child's raw proof does not match")
            roots=[]
            for a in car["actual_anchors"]:
                x=a["provided_parent_key"]; g=a["anchor_certificate"]["law"]
                need(ps[a["parent_role_index"]]==x and x in ctx and x in cy["carried_in_keys"]
                     and tag(g["key"])==tag(x) and L.opens(equation(g["key"]),values),
                     "inherited grounded law is not the exact natively used proof premise")
                roots.append({"actual_ordered_parent_key":x,"parent_role_index":a["parent_role_index"],
                              "original_grounded_evidence":a["anchor_certificate"]})
            positives.append({"actual_inherited_anchors":roots,
                              "older_single_law_templates_excluded":len(older)+len(pures),
                              "new_grounded_child":proposal})
        grounding_note="Entire eligible later certificate set inspected conditional on at least one valid structural anchor child."
    else:
        total=None
        grounding_note="No valid structural anchor child; general grounded births unrelated to an anchor were not recomputed."
    scope["certified_grounded_reinvestment_children"]=len(positives)
    return {"scope":dict(scope),"certificates":positives,"conditional_grounded_census":total,
            "grounding_note":grounding_note,"excluded_literal_older_subsumptions":excluded,"anchor_review_census":steps}
