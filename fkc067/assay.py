"""Theory-first deduction audit using only exact witnessed native behavior."""
from collections import Counter
from fkc047.observe import digest
from fkc053.verify import equation,kpair,need
from fkc053 import lambda_check as L
from fkc057.transfer import tools
from fkc063.ancestry import reviews
from fkc064.algebra import foundational,independent_has,match
from fkc064.assay import verify_receipt
from fkc064.census import track
from fkc065.assay import prepared
from fkc065.ground import Ledger,unary


def first_earlier_joint(ledger,shape,n,cut):
    for a in range(n):
        l,r=map(lambda t:ledger.eval(t,a),shape)
        if (l is not None and r is not None and max(l[1],r[1])<cut and l[2]!=r[2]
                and ledger.closed_syntax(shape[0],a)!=ledger.closed_syntax(shape[1],a)):
            return {"argument":a,"root_receipts":[l[2],r[2]],"results":[l[0],r[0]]}
    return None


def independent_earlier_absence(ledger,shape,snapshot):
    """Rebuild from the birth prefix alone; do not select from the final calculation cache."""
    rows={(f,a):(out,i) for i,(f,a,out) in enumerate(snapshot["app_cache"]) if out is not None}
    loc=tuple(snapshot["online_theory"]["teids"])
    def walk(t,q):
        if type(t) is int:
            return loc[t],-1
        if t[0]=="V":
            return q,-1
        a,b=(walk(u,q) for u in t)
        return None if a is None or b is None else rows.get((a[0],b[0]))
    for x in range(len(snapshot["id_pair"])):
        a,b=(walk(q,x) for q in shape)
        if a is not None and b is not None and a[1]!=b[1]:
            if ledger.closed_syntax(shape[0],x)!=ledger.closed_syntax(shape[1],x):
                return False
    return True


def assess(prior,logs,snapshots,p):
    dates=[p["boundary"],*p["blocks"]]
    origin=snapshots[p["boundary"]]
    ld=Ledger(snapshots,dates)
    ks=tools(ld.core,ld.tools)
    book,aliases,tag,term=track(prior,logs,origin,ks,p)
    env=L.tool_terms(ld.core,ld.tools)
    base=tuple(x["term"] for x in foundational(env,aliases))
    raw={t:(rel,call,cy) for t,rel,call,cy in reviews(logs)}
    active={t:{tag(k) for k in cy["active_out_keys"]} for t,(_,_,cy) in raw.items()}
    cs=Counter()
    for row in book["review_census"].values():
        cs.update(row)
    cs.update({"eligible_open_births_before_final_review":len(book["generalizers"]),
               "application_receipts_new_in_horizon":len(ld.rows)-ld.cuts[p["boundary"]],
               "successful_application_receipts_new_in_horizon":sum(x[2] is not None for x in ld.rows[ld.cuts[p["boundary"]]:])})
    certs=[]; illustrative=[]; omitted_prior=[]
    for code,g in book["generalizers"].items():
        t=g["period"]
        if g["lane"]!="expand":
            cs["open_active_births_not_native_expansion"]+=1
            continue
        shape=unary(g["key"])
        if shape is None:
            cs["active_expansion_births_outside_unary_two_root_scope"]+=1
            continue
        cs["raw_eligible_active_unary_expansion_births"]+=1
        rel,call,cy=raw[t]; old=book["old_bank"][t]
        older={tag(z["key"]):z for z in old}
        actual,=(e for e in call["events"] if e["ordinal"]==g["ordinal"])
        need(actual["key"]==g["key"] and actual["source"]==g["source"],"wrong native expansion birth path")
        ps=[kpair(x) for x in actual["evidence"].get("parent_laws",[])]
        usable=set(cy["carried_in_keys"]) & {kpair(x) for kind in ("red","bal") for x in call["context"][kind]}
        inherited=[{"exact_parent":y,"role":i,"earlier_native_receipt":older[tag(y)]}
                   for i,y in enumerate(ps) if y in usable and tag(y) in older]
        if not inherited:
            cs["no_prior_actual_carried_proved_premise"]+=1
            continue
        cs["new_unary_expansions_with_earlier_actual_proved_premise"]+=1
        by=term(g["key"]); old_terms=tuple(term(z["key"]) for z in old)
        if any(match(h,by) is not None for h in (*base,*old_terms)):
            cs["old_one_law_substitution_scope"]+=1
            continue
        cs["outside_earlier_one_law_scope"]+=1
        cut=ld.cuts[t]
        n0=len(snapshots[t]["id_key"])
        witness=first_earlier_joint(ld,shape,n0,cut)
        if witness is not None:
            cs["excluded_earlier_joint_ground_observations"]+=1
            if len(omitted_prior)<3:
                omitted_prior.append({"law":g["key"],"observed_at_birth":t,"earlier_joint_literal_receipt":witness})
            continue
        cs["deductions_without_earlier_joint_ground_experience"]+=1
        future=ld.right_arguments(cut,len(ld.rows)); by_pair={}
        for a,j in future.items():
            w=ld.pair(shape,a)
            if w is None:
                continue
            need(w["first_joint_ordinal"]>=cut,"actual future case already satisfied earlier joint ground conditions")
            if max(w["root_receipts"])<cut:
                cs["future_cases_only_internal_new_receipt"]+=1
                continue
            when=ld.review_of(w["first_joint_ordinal"])
            need(when>t,"new literal grounds were already seen at birth")
            if j>=ld.cuts[when]:
                cs["actual_argument_receipt_after_joint_reveal"]+=1
                continue
            cs["new_joint_groundings_after_first_theory"]+=1
            if code not in active[when]:
                cs["new_joint_groundings_but_law_inactive"]+=1
                continue
            by_pair.setdefault(tuple(sorted(w["root_receipts"])),{**w,"actual_argument_receipt":j,"reveal_period":when})
        if len(illustrative)<5:
            illustrative.append({"law":g["key"],"birth":t,"birth_expression_universe":n0,
                                 "raw_active_later_ground_pairs":len(by_pair),"ordered_prior_premise":inherited[0]})
        if len(by_pair)<2:
            cs["fewer_than_two_active_later_ground_pairs"]+=1
            cs["one_active_later_ground_pair"]+=int(bool(by_pair))
            continue
        cs["raw_theory_first_repeat_witnesses"]+=1
        proof=prepared(ld,g,cs)
        if proof is not True:
            continue
        need(independent_earlier_absence(ld,shape,snapshots[t]),"birth-only evaluator found a prior joint ground observation")
        need(all(not independent_has(v,by) for v in (*base,*old_terms)),"independent checker found a direct prior theorem instance")
        _,real_call,cy2=verify_receipt(g,tag,prior,logs,origin)
        ee,=(x for x in real_call["events"] if x["ordinal"]==g["ordinal"])
        pp=list(map(kpair,ee["evidence"].get("parent_laws",[])))
        strength=[x for x in inherited if x["exact_parent"] in set(cy2["carried_in_keys"]) and
                  x["exact_parent"] in {kpair(z) for kind in ("red","bal") for z in real_call["context"][kind]} and
                  pp[x["role"]]==x["exact_parent"] and x["earlier_native_receipt"]["period"]<t]
        need(strength and code in active[t],"prior eligible actual mathematical premise was not witnessed")
        anchor=None
        for x in strength:
            if prepared(ld,{"key":x["exact_parent"]},cs) is True:
                anchor=x;break
        if anchor is None:
            continue
        verified=[]
        for x in sorted(by_pair.values(),key=lambda w:(w["reveal_period"],w["first_joint_ordinal"],w["argument"])):
            w=prepared(ld,g,cs,x)
            if "unverified" in w:
                continue
            j=w["actual_argument_receipt"];when=w["reveal_period"]
            f,a,res=ld.rows[j]
            need(cut<=j<ld.cuts[when] and a==w["argument"] and res is not None and when>t and code in active[when]
                 and max(w["root_receipts"])>=cut and when==ld.review_of(w["first_joint_ordinal"]),
                 "independent later opportunity chronology failed")
            verified.append(w)
            if len(verified)==2:
                break
        if len(verified)<2:
            cs["not_enough_independently_verified_future_groundings"]+=1
            continue
        need(len({x["argument"] for x in verified})==2 and len({tuple(sorted(x["root_receipts"])) for x in verified})==2,
             "two distinct later actual groundings are required")
        certs.append({"theory":g,"ordered_premises":ps,"checked_earlier_native_premise":anchor,
                      "older_named_schema_bank_size":len(old_terms)+len(base),"proof_birth_application_cutoff":cut,
                      "birth_expression_ids_exhaustively_checked":n0,"later_natural_groundings":verified,
                      "active_by_review":[[j,code in active[j]] for j in p["blocks"] if j>=t]})
    cs["certified_theory_first_repeat_laws"]=len(certs)
    return {"scope":dict(cs),"certificates":certs,"diagnostic_zero_prior_examples":illustrative,
            "excluded_examples_with_prior_joint_case":omitted_prior,"verified_application_prefix_cuts":dict(ld.cuts),
            "application_tape_sha256":digest(ld.rows),"review_census":book["review_census"]}
