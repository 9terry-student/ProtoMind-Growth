"""Exploratory historical 073 pilot constructor readout only; no new learning.

Run from the repository root with PYTHONPATH=.  Uses the two already documented
retrospective pilot alias witnesses at birth. Not a prospective claim.
"""
from collections import Counter
from functools import lru_cache
import json,sys
from pathlib import Path
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need,equation,kpair,raw
from fkc056.counterfactual import show,shadow,check_full
from fkc058.run import write
from fkc063.ancestry import reviews
from fkc073.ancestry_input import before
from fkc074.bank import historical_plan,checked_frame
from fkc074.source import member,previous,ROOT


def anatomy(k):
    x,y=V.parse_key(k)
    return V.size(x),V.size(y),len(V.tvars(x)|V.tvars(y))


def probe(s):
    p=historical_plan("pilot");fr=checked_frame(p,s);old,f,r,state=previous(p,s)
    a,=[x for x in fr["anchors"] if x["terminal_pool"]=="active"]
    h=a["child"];t=a["birth_review"];key=str(t)
    alias=json.loads((ROOT/"results/pilot_earlier_spelling_audit.json").read_bytes())
    ix,=(x for x in alias["lineages"] if x["seed"]==s)
    hit,=(z for z in ix["cases"] if z["child"]==h)
    need(hit["status"]=="prior_operational_spelling","not the historical matched anchor")
    producers={x["source"] for x in hit["matches"]}
    historical=set()
    for _,rel,call,cy in reviews(before(old,s)):
        historical.update(x["child"] for x in rel["events"])
        if call:historical.update(call["raw"])
        if cy:
            for group in ("carried_in_keys","expansion_input_keys","active_out_keys","dormant_out_keys"):historical.update(cy[group])
    with ZipFile(f) as z:
        for u in old["blocks"]:
            d,_=member(z,r,f"{s}/shared-P{u:02d}.trace.json.gz")
            if u>=t:break
            historical.update(x["child"] for x in d["relations"][str(u)]["events"])
            historical.update(d["calls"][str(u)]["raw"])
            for group in ("carried_in_keys","expansion_input_keys","active_out_keys","dormant_out_keys"):
                historical.update(d["audit"][str(u)]["cycle"][group])
        cp=member(z,r,f"{s}/shared-P{t:02d}.checkpoint.json.gz")[0]["final_checkpoint"]
    obs=d["constructor_inputs_exact"][key];original=d["calls"][key]
    show(obs,original);groups={raw(x):g for g in ("red","bal") for x in obs[g]}
    need(h in groups,"missing actual input H")
    used={e["key"]:[kpair(k) for k in e["evidence"].get("parent_laws",[])] for e in original["events"]}
    targets={k:ks for k,ks in used.items() if h in ks}
    need(set(targets)=={v["child"] for v in a["prior_explicit_uses"] if v["same_review"] and v["lane"]=="expand"},"wrong full exposure")
    reserved=producers|set().union(*map(set,targets.values()))
    already={"==".join(v) for v in obs["kw"]["delta_processed_keys"]}
    choices=[]
    for g,group in groups.items():
        if group==groups[h] and (g in already)==(h in already) and g not in reserved:
            x=tuple(abs(u-v) for u,v in zip(anatomy(h),anatomy(g)))
            choices.append((sum(x),x,g))
    sham=min(choices)[2] if choices else None
    historical.update(groups)
    historical.update(e["child"] for e in d["relations"][key]["events"] if e["lane"]=="extract")
    env=L.tool_terms(cp,obs["tools"])
    @lru_cache(maxsize=250000)
    def closed(t):return L.norm(L.lower(t,env))
    @lru_cache(maxsize=300000)
    def shape(t):
        if not V.tvars(t):return ("c",)
        if V.is_var(t):return ("v",)
        return ("a",shape(t[0]),shape(t[1]))
    def skeleton(k):
        a,b=map(shape,V.parse_key(k));return min((a,b),(b,a))
    def signature(k):
        def one(l,r):
            variables={}
            def part(t):
                if not V.tvars(t):return ("c",closed(t))
                if V.is_var(t):return ("v",variables.setdefault(t[1],len(variables)))
                return ("a",part(t[0]),part(t[1]))
            return part(l),part(r)
        l,r=V.parse_key(k);return min(one(l,r),one(r,l))
    wanted={skeleton(k) for k in targets}
    def index(ks):
        out={}
        for k in sorted(ks):
            if skeleton(k) in wanted:out.setdefault(signature(k),k)
        return out
    old_ix=index(historical)
    shadowed={};summary={}
    for mode,law in (("baseline",None),("without_H",h),("sham",sham)):
        if mode=="sham" and sham is None:continue
        response,meta,cost=shadow(cp,obs,law,f"{s}/old-pilot/{t}/{mode}")
        if mode=="baseline":check_full(original,response)
        summary[mode]={"omitted":law,"raw":len(response["raw"]),"checked_events":meta,
                       "ordered_results_digest":digest(response["events"]),"raw_digest":digest(response["raw"]),"cost":cost}
        shadowed[mode]=index(response["raw"])
    examined=[]
    for k,parents in sorted(targets.items()):
        z=signature(k)
        examined.append({"child":k,"actual_ordered_parents":parents,"same_islands_before":old_ix.get(z),
                         "responses":{mode:ix.get(z) for mode,ix in shadowed.items()}})
    return {"scope":"EXPLORATORY_073_PILOT_ONLY","seed":s,"period":t,"anchor":h,"producer_retained":producers<=groups.keys(),
            "original_profile":anatomy(h),"sham_profile":anatomy(sham) if sham else None,
            "all_previous_or_input_exact_keys":len(historical),"runs":summary,"cases":examined}


if __name__=="__main__":
    d=Path(sys.argv[1])
    for s in (54001,54007):
        p=d/f"old-pilot-shadow-{s}.json"
        if p.exists():raise ValueError("preserve existing diagnostic")
        q=probe(s);write(p,q)
        print(s,q["producer_retained"],q["original_profile"],q["sham_profile"],{k:x["raw"] for k,x in q["runs"].items()},flush=True)
        for r in q["cases"]:print(r["child"],r["same_islands_before"],{k:bool(w) for k,w in r["responses"].items()},flush=True)
