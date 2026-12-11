"""Offline exact abstraction and operative-reach referee. Never supplies native input."""
from collections import Counter
from functools import lru_cache

from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need
from fkc056.counterfactual import row_key
from fkc063.ancestry import reviews
from .algebra import checked_application,encode,foundational,independent_has,match
from .census import track


def select_pair(g,workspace,cnt,term):
    """Find two witnessed instances not already compressed by one previous schema."""
    old=tuple((r,r["term"] if "term" in r else term(r["key"])) for r in workspace)
    choices=[]
    for r,a in old:
        if r["lane"]=="foundation":
            continue
        w=match(g,a)
        if w is not None and match(a,g) is None:
            choices.append((r,a,w))
    cnt["strict_prior_instance_occurrences"]+=len(choices)
    if len(choices)<2:
        cnt["generators_with_fewer_than_two_strict_prior_instances"]+=1
        return None,old
    cnt["generators_with_at_least_two_strict_prior_instances"]+=1

    @lru_cache(maxsize=None)
    def covers(a):
        return frozenset(j for j,(_,h) in enumerate(old) if match(h,a) is not None)
    for i,one in enumerate(choices):
        r,a,w=one
        for two in choices[i+1:]:
            s,b,v=two
            if match(a,b) is not None or match(b,a) is not None:
                cnt["comparable_prior_pairs"]+=1
                continue
            cnt["incomparable_prior_pairs_checked"]+=1
            if covers(a)&covers(b):
                cnt["prior_common_schema_exclusions"]+=1
                continue
            return (one,two),old
    cnt["no_new_older_pair_compression"]+=1
    return None,old


def verify_receipt(r,tag,prior,logs,origin):
    """Independent raw-evidence check: exclude every earlier observed shape."""
    m=tag(r["key"]); t=r["period"]; lane=r["lane"]
    for container in (prior,logs):
        for period,rel,call,cy in reviews(container):
            if period>=t:
                continue
            q=[e["child"] for e in rel["events"]]
            if call:
                q.extend(call["raw"])
                for k in ("red","bal"):
                    q.extend(map(kpair,call["context"][k]))
            if cy:
                for k in ("carried_in_keys","expansion_input_keys","active_out_keys","dormant_out_keys"):
                    q.extend(cy.get(k,[]))
            need(m not in set(map(tag,q)),"purported novel theorem appeared earlier")
    for k in ("active_red","active_bal","dormant_red","dormant_bal"):
        need(all(tag(row_key(x))!=m for x in origin["online_theory"][k]),"source inventory already contained purported novelty")
    for period,rel,call,cy in reviews(logs):
        if period!=t:
            continue
        ext=[x for x in rel["events"] if x["lane"]=="extract"]
        rev=[x for x in rel["events"] if x["lane"]=="revision"]
        exp=call["events"]
        exact=(ext if lane=="extract" else exp if lane=="expand" else rev)
        name="key" if lane=="expand" else "child"
        need(sum(x[name]==r["key"] and x["source"]==r["source"] and (lane!="expand" or x["ordinal"]==r["ordinal"]) for x in exact)==1,
             "cited native proof was not exactly recorded")
        before=[]
        if lane!="extract":
            before.extend(x["child"] for x in ext)
            for k in ("red","bal"):
                before.extend(map(kpair,call["context"][k]))
        if lane=="revision":
            before.extend(x["key"] for x in exp)
            before.extend(call["raw"])
        for x in exact:
            if x[name]==r["key"] and x["source"]==r["source"] and (lane!="expand" or x["ordinal"]==r["ordinal"]):
                break
            before.append(x[name])
        need(m not in set(map(tag,before)),"novel term appeared earlier during birth review")
        return rel,call,cy
    raise ValueError("missing exact proof date")


def check_certificate(g,e,pair,older,prior,logs,origin,env,tag,term):
    x=term(g["key"]); y=term(e["key"])
    (a,aa,u),(b,bb,v)=pair
    need(a["period"]<g["period"] and b["period"]<g["period"]<e["period"],
         "misordered older instances or fresh consequence")
    need(checked_application(x,aa,u) and checked_application(x,bb,v)
         and independent_has(x,aa) and independent_has(x,bb)
         and not any(independent_has(p,q) for p,q in ((aa,x),(bb,x),(aa,bb),(bb,aa))),
         "not two strict incomparable witnessed instances")
    need(all(not independent_has(h,y) and not (independent_has(h,aa) and independent_has(h,bb)) for _,h in older),
         "independent referee found an earlier single-law proof schema")
    for z in (a,b,g,e):
        need(L.opens(equation(z["key"]),env),"independent open S/K proof failed")
    gr,gc,gy=verify_receipt(g,tag,prior,logs,origin)
    _,ec,ey=verify_receipt({**e,"lane":"expand"},tag,prior,logs,origin)
    need(tag(g["key"]) in {tag(k) for k in gy["active_out_keys"]},"generalization was not active at birth")
    exact,=(q for q in ec["events"] if q["ordinal"]==e["ordinal"])
    parents=list(map(kpair,exact["evidence"].get("parent_laws",[])))
    i=e["parent_role_index"]
    exposed={kpair(k) for group in ("red","bal") for k in ec["context"][group]}
    need(parents==e["ordered_parents"] and parents[i]==e["parent"] and tag(e["parent"])==tag(g["key"])
         and e["parent"] in exposed and e["parent"] in ey["carried_in_keys"],"generalizer was not the exact carried and eligible ordered parent")
    prior_events={(t,tag(z["child"])) for t,rel,_,_ in reviews([*prior,*logs]) if t<g["period"] for z in rel["events"]}
    need(all((z["period"],tag(z["key"])) in prior_events for z in (a,b)),"earlier instances lack their native construction receipts")


def assess(prior,logs,origin,keys,values,p):
    book,aliases,tag,term=track(prior,logs,origin,keys,p)
    base=foundational(values,aliases)
    cnt=Counter()
    cnt["historical_native_proof_forms"]=book["historic_native_proof_forms"]
    cnt["foundational_schema_templates"]=len(base)
    cnt["foundational_templates_without_named_atom"]=sum(not r["named_primitive"] for r in base)
    cnt["eligible_open_births_before_final_review"]=len(book["generalizers"])
    cnt["open_births_actually_reused_for_a_fresh_expansion"]=len(book["consumers"])
    for q in book["review_census"].values():
        cnt.update(q)

    witnesses=[]
    for signature,uses in book["consumers"].items():
        g=book["generalizers"][signature]; x=term(g["key"])
        raw_bank=book["old_bank"][g["period"]]
        pair,bank=select_pair(x,(*base,*raw_bank),cnt,term)
        if pair is None:
            continue
        cnt["new_common_schemas_among_reused_births"]+=1
        distinct={}
        for child in uses:
            distinct.setdefault(tag(child["key"]),child)
        cnt["new_common_schema_with_later_unique_uses"]=cnt["new_common_schema_with_later_unique_uses"]+len(distinct)
        receives=0
        for e in distinct.values():
            y=term(e["key"])
            if any(match(h,y) is not None for _,h in bank):
                cnt["later_consequence_already_in_old_one_law_scope"]+=1
                continue
            check_certificate(g,e,pair,bank,prior,logs,origin,values,tag,term)
            (a,aa,u),(b,bb,v)=pair
            simple=match(x,y)
            if simple is not None:
                need(checked_application(x,y,simple),"direct consequence match does not apply")
            base_roles={tag(k) for k in g["parents"]}
            q={"generalization":g,"older_instances":[{**a,"substitution":encode(u)},{**b,"substitution":encode(v)}],
               "fresh_consequence":e,"fresh_consequence_direct_instance":encode(simple),
               "both_older_instances_actual_generalizer_parents":tag(a["key"]) in base_roles and tag(b["key"]) in base_roles,
               "historical_bank_equations":len(raw_bank),"foundational_schemes":len(base),
               "historical_witness_bank_digest":digest([[r["period"],r["key"]] for r in raw_bank])}
            witnesses.append(q);receives+=1
        if receives:
            cnt["operative_generalizers"]+=1
    cnt["certified_fresh_consequences"]=len(witnesses)
    cnt["direct_new_instances_of_schema"]=sum(z["fresh_consequence_direct_instance"] is not None for z in witnesses)
    cnt["both_old_instances_actual_generalizer_parents"]=sum(z["both_older_instances_actual_generalizer_parents"] for z in witnesses)
    match.cache_clear()
    return {"scope":dict(cnt),"review_census":book["review_census"],"witnesses":witnesses}
