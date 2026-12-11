"""Chronological first-observed ledger and actual ordered reuse from authenticated native history."""
from collections import Counter
from functools import lru_cache
from fkc053.verify import kpair,need
from fkc056.counterfactual import row_key
from fkc057.transfer import meaning
from fkc063.ancestry import reviews
from .algebra import alias_map,expression,occurs_variable


def track(prior,logs,origin,keys,p):
    aliases=alias_map(keys)
    tag=lru_cache(maxsize=None)(lambda x:meaning(x,keys))
    term=lru_cache(maxsize=None)(lambda x:expression(x,aliases))
    known=set(); proved={}
    def remember(k):
        known.add(tag(k))
    def occurrence(e,t):
        return {"key":e["child"],"period":t,"lane":e["lane"],"source":e["source"],
                "parents":e["parents"],"typed":e["typed"]}
    old_dates=[]
    for t,r,call,cy in reviews(prior):
        old_dates.append(t)
        for e in r["events"]:
            x=occurrence(e,t); k=tag(x["key"])
            proved.setdefault(k,x);known.add(k)
        if call:
            for k in call["raw"]:
                remember(k)
            for group in ("red","bal"):
                for k in call["context"][group]:
                    remember(kpair(k))
        if cy:
            for category in ("carried_in_keys","expansion_input_keys","active_out_keys","dormant_out_keys"):
                for k in cy.get(category,[]):
                    remember(k)
    need(old_dates==list(range(4,p["boundary"]+1,4)),"historical native archive is not a continuous chronology")
    for name in ("active_red","active_bal","dormant_red","dormant_bal"):
        for a in origin["online_theory"][name]:
            remember(row_key(a))
    begin_historical=len(proved)
    old_bank={}; candidate={}; consumer={}; by_review={}
    new_reviews=[]
    for t,r,call,cy in reviews(logs):
        new_reviews.append(t)
        need(call is not None and cy is not None,"native proof context not archived")
        d=Counter(); by_review[str(t)]=d
        old_bank[t]=tuple(proved.values())
        exposed={kpair(k) for group in ("red","bal") for k in call["context"][group]}
        usable=exposed & set(cy["carried_in_keys"])
        active={tag(k) for k in cy["active_out_keys"]}
        eligible={}
        def observe(e):
            k=e["key"]; m=tag(k)
            if m in known:
                return False
            known.add(m)
            d["first_observed_proved_forms"]+=1
            d[f"first_{e['lane']}"]+=1
            if m in active:
                d["first_active_at_birth"]+=1
                if any(occurs_variable(x) for x in term(k)):
                    d["first_open_active_at_birth"]+=1
                    if t<p["periods"]:
                        eligible[m]=e
                    else:
                        d["open_active_at_final_review_right_censored"]+=1
            return True
        for e in r["events"]:
            if e["lane"]=="extract":
                observe(occurrence(e,t))
        for k in exposed:
            remember(k)
        for e in call["events"]:
            parents=[kpair(q) for q in e["evidence"].get("parent_laws",[])]
            if not observe({"key":e["key"],"period":t,"lane":"expand","source":e["source"],"ordered_parents":parents,
                            "ordinal":e["ordinal"],"parents":parents}):
                continue
            for pos,k in enumerate(parents):
                a=tag(k)
                if k not in usable or a not in candidate:
                    continue
                second={"key":e["key"],"period":t,"source":e["source"],"ordinal":e["ordinal"],"ordered_parents":parents,
                        "parent":k,"parent_role_index":pos}
                d["fresh_expansion_carried_parent_incidences"]+=1
                consumer.setdefault(a,[]).append(second)
        for k in call["raw"]:
            remember(k)
        for e in r["events"]:
            if e["lane"]=="revision":
                observe(occurrence(e,t))
            if e["lane"] not in ("extract","expand","revision"):
                remember(e["child"])
        for e in r["events"]:
            x=occurrence(e,t);m=tag(x["key"])
            proved.setdefault(m,x)
            known.add(m)
        for group in ("active_out_keys","dormant_out_keys"):
            for k in cy[group]:
                remember(k)
        candidate.update(eligible)
    need(new_reviews==p["blocks"],"new raw reviews differ from registry")
    return {"historic_native_proof_forms":begin_historical,"old_bank":old_bank,"generalizers":candidate,
            "consumers":consumer,"review_census":by_review},aliases,tag,term
