"""Certify an actual two-link native chain before any joint ground observation."""
from collections import Counter
from functools import lru_cache

from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import kpair,need
from fkc056.counterfactual import row_key
from fkc057.transfer import tools
from fkc063.ancestry import reviews
from fkc064.algebra import foundational,independent_has,match
from fkc064.assay import verify_receipt
from fkc064.census import track
from fkc065.assay import prepared
from fkc065.ground import Ledger,unary
from fkc067.assay import first_earlier_joint,independent_earlier_absence


def assess(prior,logs,snapshots,p,bank):
    dates=[p["boundary"],*p["blocks"]]
    origin=snapshots[p["boundary"]]; led=Ledger(snapshots,dates)
    keys=tools(led.core,led.tools)
    book,aliases,tag,term=track(prior,logs,origin,keys,p)
    roots={tag(x["law"]["key"]):x for x in bank["anchors"]}
    need(len(roots)==len(bank["anchors"]),"duplicate prior independent true theory")
    env=L.tool_terms(led.core,led.tools)
    base=tuple(x["term"] for x in foundational(env,aliases))
    raw={t:(r,c,y) for t,r,c,y in reviews(logs)}
    active={t:{tag(k) for k in cy["active_out_keys"]} for t,(_,_,cy) in raw.items()}
    baseline_active={tag(row_key(z)) for box in ("active_red","active_bal") for z in origin["online_theory"][box]}
    need(set(roots)<=baseline_active,"prior anchor no longer active in exact inherited state")
    counts=Counter(original_still_ungrounded_anchors=len(roots))
    for row in book["review_census"].values():
        counts.update(row)

    @lru_cache(maxsize=None)
    def zero(k,t):
        u=unary(k)
        return u is not None and first_earlier_joint(led,u,len(snapshots[t]["id_key"]),led.cuts[t]) is None

    def proof_check(g,selected):
        rel,call,cy=verify_receipt(g,tag,prior,logs,origin)
        exact,=(x for x in call["events"] if x["ordinal"]==g["ordinal"])
        ps=[kpair(v) for v in exact["evidence"].get("parent_laws",[])]
        exposed={kpair(z) for typ in ("red","bal") for z in call["context"][typ]}
        j,k=selected["role"],selected["key"]
        need(ps==g["ordered_parents"] and exact["key"]==g["key"] and exact["source"]==g["source"]
             and k in set(cy["carried_in_keys"])&exposed and ps[j]==k
             and tag(g["key"]) in set(map(tag,cy["active_out_keys"])),
             "a recorded carried ordered actual proof premise failed its second check")

    @lru_cache(maxsize=8)
    def basis(t):
        return (*base,*(term(a["key"]) for a in book["old_bank"][t]))

    middles={}; final={}; reached=set(); used=set(); originals_used=set(); census={}; diagnostic=[]
    for t in p["blocks"]:
        _,call,cy=raw[t]
        considered=Counter();census[str(t)]=considered
        incoming=set(cy["carried_in_keys"]); exposed={kpair(v) for z in ("red","bal") for v in call["context"][z]}
        eligible=incoming&exposed
        eroot={tag(v) for v in eligible}&roots.keys()
        reached.update(eroot);considered["original_anchors_eligible_this_review"]=len(eroot)
        for e in call["events"]:
            parents=[kpair(v) for v in e["evidence"].get("parent_laws",[])]
            root_roles=[(i,k,tag(k)) for i,k in enumerate(parents) if k in eligible and tag(k) in roots]
            mid_roles=[(i,k,tag(k)) for i,k in enumerate(parents)
                       if k in eligible and tag(k) in middles and middles[tag(k)][0]["middle"]["period"]<t]
            considered["actual_ordered_original_anchor_incidences"]+=len(root_roles)
            considered["actual_ordered_intermediate_incidences"]+=len(mid_roles)
            originals_used.update(m for _,_,m in root_roles); used.update(m for _,_,m in mid_roles)
            if not root_roles and not mid_roles:
                continue
            identity=tag(e["key"]); g=book["generalizers"].get(identity)
            if g is None or g["lane"]!="expand" or g["period"]!=t or g["ordinal"]!=e["ordinal"]:
                if t==p["periods"]:
                    considered["last_review_ordered_anchor_or_middle_incidence_events"]+=1
                continue
            if not unary(g["key"]):
                considered["outside_unary_two_root_scope"]+=1
                continue
            considered["first_active_open_anchored_or_inherited_child_candidates"]+=1
            formula=term(g["key"])
            earlier=basis(t)
            if any(match(v,formula) is not None for v in earlier):
                considered["old_one_law_substitution_excluded_child"]+=1
                continue
            if not zero(g["key"],t):
                considered["child_already_jointly_grounded_at_its_birth"]+=1
                continue
            first=[]
            for i,k,m in root_roles:
                if not zero(roots[m]["law"]["key"],t):
                    considered["older_root_experienced_by_first_link_birth"]+=1
                    continue
                first.append({"root":roots[m],"middle":g,"first_role":{"key":k,"role":i}})
            second=[]
            for i,k,m in mid_roles:
                for path in middles[m]:
                    old=path["root"]["law"]["key"]; mid=path["middle"]["key"]
                    if not zero(old,t) or not zero(mid,t):
                        considered["prior_link_empirically_grounded_before_second_link"]+=1
                        continue
                    second.append({**path,"terminal":g,"second_role":{"key":k,"role":i}})
            if not first and not second:
                continue
            if prepared(led,g,considered) is not True:
                continue
            need(independent_earlier_absence(led,unary(g["key"]),snapshots[t]) and
                 all(not independent_has(h,formula) for h in earlier),"independent verifier rejected theory novelty")
            for path in first:
                need(independent_earlier_absence(led,unary(path["root"]["law"]["key"]),snapshots[t]),
                     "first-link root had a literal observation")
                proof_check(g,path["first_role"])
            if first:
                middles[identity]=first
                considered["verified_first_link_new_ungrounded_laws"]+=1
                if len(diagnostic)<5:
                    diagnostic.append(first[0])
            if not second:
                continue
            considered["verified_second_link_new_ungrounded_laws_before_retention"]+=1
            life=[[d,identity in active[d]] for d in p["blocks"] if d>=t]
            if len(life)<2 or not all(x[1] for x in life):
                considered["second_link_not_active_through_later_review"]+=1
                continue
            path=second[0]
            for q in (path["root"]["law"]["key"],path["middle"]["key"]):
                need(independent_earlier_absence(led,unary(q),snapshots[t]),"earlier link had a literal joint observation")
            proof_check(g,path["second_role"])
            need(len({tag(path[v]["key"]) for v in ("middle","terminal")} | {tag(path["root"]["law"]["key"])})==3,
                 "developmental chain does not have three distinct equations")
            final[identity]={**path,"terminal_active_review_trajectory":life}
        counts.update(considered)
    counts["distinct_original_anchors_ever_eligible"]=len(reached)
    counts["distinct_original_anchors_actually_used"]=len(originals_used)
    counts["distinct_new_middle_laws_actually_used_later"]=len(used)
    counts["certified_two_link_unexperienced_theory_cascades"]=len(final)
    return {"scope":dict(counts),"first_link_examples":diagnostic,"certificates":list(final.values()),
            "review_census":census,"verified_application_prefix_cuts":dict(led.cuts),
            "application_tape_sha256":digest(led.rows)}
