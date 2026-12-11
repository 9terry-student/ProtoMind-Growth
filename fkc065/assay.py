"""Grounded chronology of naturally born law; no new executions are used as examples."""
from collections import Counter
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,need
from fkc057.transfer import tools as tool_keys
from fkc063.ancestry import reviews
from fkc064.assay import verify_receipt
from fkc064.census import track
from .ground import Ledger,SemanticMismatch,truth_witness,unary


def prepared(ledger,law,scope,datum=None):
    try:
        if datum is None:
            args=L.tool_terms(ledger.core,ledger.tools)
            if not L.opens(equation(law["key"]),args):
                raise SemanticMismatch("native open equation disagreed under independent primitive semantics")
            return True
        return truth_witness(ledger,unary(law["key"]),datum)
    except SemanticMismatch as e:
        scope["independent_semantic_disagreements"]+=1
        return {"unverified":str(e)}
    except (AssertionError,RecursionError) as e:
        if not isinstance(e,RecursionError) and str(e)!="independent lambda bound reached":
            raise
        scope["independent_semantics_bounded_unresolved"]+=1
        return {"unverified":"independent primitive normalizer bound"}


def assess(prior,logs,snapshots,p):
    dates=[p["boundary"],*p["blocks"]]
    ledger=Ledger(snapshots,dates)
    origin=snapshots[p["boundary"]]
    keys=tool_keys(ledger.core,ledger.tools)
    d,_,tag,_=track(prior,logs,origin,keys,p)
    active={t:{tag(k) for k in cy["active_out_keys"]} for t,_,_,cy in reviews(logs)}
    scope=Counter()
    for q in d["review_census"].values():
        scope.update(q)
    scope["prestage_native_application_receipts"]=ledger.cuts[dates[0]]
    scope["new_native_application_receipts"]=len(ledger.rows)-ledger.cuts[dates[0]]
    scope["new_successful_native_application_receipts"]=sum(q[2] is not None for q in ledger.rows[ledger.cuts[dates[0]]:])
    scope["eligible_open_births_before_final_review"]=len(d["generalizers"])
    scope["open_births_actually_reused_for_a_fresh_expansion"]=len(d["consumers"])
    positive=[];invalid=[];representative=[]
    def rejected(g,q,e):
        if len(invalid)<5:
            invalid.append({"law":g["key"],"birth":g["period"],"ground":q,"reason":e["unverified"]})
    for key,g in d["generalizers"].items():
        shape=unary(g["key"])
        if shape is None:
            scope["open_births_outside_unary_two_root_scope"]+=1
            continue
        scope["eligible_open_unary_two_root_schema_births"]+=1
        prior_period=g["period"]-4
        previous=ledger.cuts[prior_period]
        birth=ledger.cuts[g["period"]]
        earlier={}
        earlier_trials=ledger.right_arguments(0,previous)
        for q,i in earlier_trials.items():
            r=ledger.pair(shape,q)
            if r is not None and r["first_joint_ordinal"]<previous:
                sig=tuple(sorted(r["root_receipts"]))
                earlier.setdefault(sig,{**r,"actual_argument_receipt":i})
        if len(earlier)<2:
            scope["without_two_distinct_historical_ground_witnesses"]+=1
            scope["with_one_historical_ground_witness"]+=int(bool(earlier))
            continue
        scope["with_two_distinct_prewitnessed_older_groundings"]+=1
        scope["earlier_ground_receipt_pair_occurrences"]+=len(earlier)
        later=[]
        future_trial=ledger.right_arguments(birth,len(ledger.rows))
        scope["future_ground_argument_trials"]+=len(future_trial)
        future_all=0
        for q,j in future_trial.items():
            r=ledger.pair(shape,q)
            if r is None:
                continue
            if r["first_joint_ordinal"]<birth:
                scope["future_argument_but_joint_grounding_already_available_at_birth"]+=1
                continue
            sig=tuple(sorted(r["root_receipts"]))
            if max(sig)<birth:
                scope["future_internal_row_only_no_new_root"]+=1
                continue
            need(sig not in earlier,"purported newly observed right after birth has an older joint receipt")
            t=ledger.review_of(r["first_joint_ordinal"])
            need(t>g["period"],"nonlater joint reveal")
            if j>=ledger.cuts[t]:
                scope["future_operand_receipt_after_pair_reveal_review"]+=1
                continue
            future_all+=1
            scope["new_groundings_with_exact_later_joint_native_receipts"]+=1
            if key not in active[t]:
                scope["new_joint_groundings_when_schema_inactive"]+=1
                continue
            later.append({**r,"actual_argument_receipt":j,"reveal_period":t})
        if future_all:
            scope["schemas_with_new_observation_relation_after_birth"]+=1
            if len(representative)<4:
                representative.append({"law":g["key"],"birth":g["period"],"earlier_ground_receipt_pairs":len(earlier),
                                       "later_new_grounding_receipt_pairs":future_all,"active_joint_reveals":len(later)})
        if not later:
            scope["older_grounded_schemas_without_active_future_reveal"]+=1
            continue
        scope["raw_eligible_active_grounded_anticipation_schemas"]+=1
        w=prepared(ledger,g,scope)
        if w is not True:
            rejected(g,None,w);continue
        _,_,g_cycle=verify_receipt(g,tag,prior,logs,origin)
        need(key in set(map(tag,g_cycle["active_out_keys"])),"new unary law was not active at birth")
        verified_older=[]
        for sample in earlier.values():
            exact=prepared(ledger,g,scope,sample)
            if "unverified" in exact:
                rejected(g,sample,exact);continue
            need(exact["first_joint_ordinal"]<previous and ledger.rows[exact["actual_argument_receipt"]][1]==exact["argument"]
                 and ledger.rows[exact["actual_argument_receipt"]][2] is not None
                 and exact["actual_argument_receipt"]<previous,"past grounding receipt not literally witnessed before birth review")
            verified_older.append(exact)
            if len(verified_older)==2:
                break
        if len(verified_older)<2:
            scope["not_enough_independently_verified_older_witnesses"]+=1
            continue
        for sample in later:
            exact=prepared(ledger,g,scope,sample)
            if "unverified" in exact:
                rejected(g,sample,exact);continue
            t=exact["reveal_period"]; row=ledger.rows[exact["actual_argument_receipt"]]
            need(birth<=exact["actual_argument_receipt"]<ledger.cuts[t] and row[1]==exact["argument"]
                 and row[2] is not None and max(exact["root_receipts"])>=birth
                 and exact["first_joint_ordinal"]>=birth and t==ledger.review_of(exact["first_joint_ordinal"])
                 and len({x["argument"] for x in (*verified_older,exact)})==3
                 and len({tuple(sorted(x["root_receipts"])) for x in (*verified_older,exact)})==3
                 and key in active[t],"wrong native future receipt ordering, distinctness, or active trace")
            carried=d["consumers"].get(key,[])
            positive.append({"law":g,"older_groundings":verified_older,"new_future_grounding":exact,
                "older_comparison_review":prior_period,"birth_application_cutoff":birth,
                "active_reviews_until_reveal":[[j,key in active[j]] for j in p["blocks"] if g["period"]<=j<=t],
                "actual_expansion_parent_incidences_in_new_horizon":len(carried),
                "example_actual_later_expansion":carried[0] if carried else None})
            break
    scope["certified_grounded_anticipation_schemas"]=len(positive)
    scope["certified_schemas_also_later_used_as_proof_parent"]=sum(z["actual_expansion_parent_incidences_in_new_horizon"]>0 for z in positive)
    return {"scope":dict(scope),"certificates":positive,"illustrative_scope_funnel":representative,
            "independent_checker_exclusions":invalid,
            "verified_application_prefix_cuts":dict(ledger.cuts),"application_tape_sha256":digest(ledger.rows),
            "review_census":d["review_census"]}
