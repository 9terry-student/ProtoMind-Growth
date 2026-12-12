"""Check conservative screens and duplicate denominators on two sealed 073 pilot reviews.

Use exact historical exposure; no changes to any learner or FKC-074 endpoint.
One class may contain many tool spellings in a single review.
"""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from types import SimpleNamespace
import sys,json
from fkc045 import verify as V
from fkc046.verify import canonical
from fkc047.verify import finite_key
from fkc053 import lambda_check as L
from fkc053.verify import need,kpair,equation
from fkc058.run import write
from fkc070.bank import closed_values
from fkc074.bank import historical_plan
from fkc074.source import member,previous
from fkc074.legacy_alias import quotient,Absent

def census(s,d):
    def read(k):return json.loads((d/f"old-pilot-{k}-{s}.json").read_bytes())
    b=read("broad");t=b["review"];shadow=read("shadow");forw=read("forward")
    need(t==shadow["period"] and s==shadow["seed"]==forw["seed"]==b["seed"],"pilot history alignment")
    old,f,r,_=previous(historical_plan("pilot"),s)
    with ZipFile(f) as z:
        trace=member(z,r,f"{s}/shared-P{t}.trace.json.gz")[0]
        cp=member(z,r,f"{s}/shared-P{t}.checkpoint.json.gz")[0]["final_checkpoint"]
    j=str(t);cut=trace["law_provenance"]["ground_support"][j]["cache_prefix_at_constructor_entry"]
    call=trace["calls"][j];tools=call["context"]["tools"];cy=trace["audit"][j]["cycle"]
    carried=set(cy["carried_in_keys"]);admit={kpair(l) for g in ("red","bal") for l in call["context"][g]}
    need(cut==b["snapshot_cut"] and carried<=admit,"unverified chronology or input")
    closure=closed_values(cp);env=L.tool_terms(cp,tools)
    rows=cp["app_cache"];ld=SimpleNamespace(rows=rows,pairs={(f,a):(i,w) for i,(f,a,w) in enumerate(rows)})
    def image(k):
        pair,receipts=quotient(V.parse_key(k),tools,cut,ld,closure)
        need(L.opens(equation(k),env),"unproved result")
        return pair,receipts
    by_key={e["key"]:e for e in call["events"]}
    summary=Counter();catalog={};all_rows=[]
    for case in b["cases"]:
        k=case["child"];e=by_key[k];a=case["origin"];summary[a]+=1
        ps=list(dict.fromkeys(kpair(v) for v in e["evidence"]["parent_laws"]))
        ls=[g for g in ps if g in carried];need(ls,"missing prior parent")
        result={"ordinal":e["ordinal"],"child":k,"source":e["source"],"prior_carried":ls,
                "other_admitted":[g for g in ps if g in admit-carried],"prior_instance_screen":a,
                "active":k in cy["active_out_keys"]}
        try:x,support=image(k)
        except Absent as error:
            result["unresolved"]=str(error);summary[a+"_without_fully_known_closed_islands"]+=1
        else:
            need([V.J(z) for z in x]==case["image"] and x[0]!=x[1],"raw cache replay or degeneracy")
            left,right=x;alpha=canonical(*x);sig=finite_key([V.J(z) for z in x],range(len(cp["id_key"])))
            result.update(image=x,closed_receipts=support)
            if a=="NO_MATCH_IN_SCOPE":
                group=catalog.setdefault(sig,{"form":x,"keys":[],"representative":k,"active_keys":[]})
                need(alpha==canonical(*group["form"]),"inconsistent alpha quotient")
                group["keys"].append(k)
                if result["active"]:group["active_keys"].append(k)
                summary["no_match_with_all_closed_receipts"]+=1
                summary["of_these_at_least_two_distinct_carried"]+=int(len(ls)>=2)
                summary["of_these_at_least_two_distinct_inputs"]+=int(len(set(ps)&admit)>=2)
                summary["of_these_active_at_birth"]+=int(result["active"])
        all_rows.append(result)
    entries=list(catalog.values())
    summary["known_islands_no_match_distinct_eid_classes"]=len(entries)
    summary["of_these_distinct_classes_active_at_birth"]=sum(bool(z["active_keys"]) for z in entries)
    summary["matched_H_immediate_children"]=len(shadow["cases"])
    for z in shadow["cases"]:
        rr=z["responses"];need(rr["baseline"] and rr["sham"] and not rr["without_H"],"not a simple removal")
        summary["earlier_exact_closed_normal_form"]+=int(bool(z["same_islands_before"]))
        rows=[q for q in forw["checks"] if q["target"]==z["child"]]
        need(len(rows)==2,"both earlier cutoff checks required")
        if all(q["status"]=="WITNESSED" for q in rows):
            summary["both_cuts_closed_witness"]+=1
            summary["both_cuts_and_source_proof_predates_birth_review"]+=int(rows[0]["source_first"][0]<t)
    return {"scope":"RETROSPECTIVE_073_PILOT_DENOMINATORS_ONLY","seed":s,"period":t,"counts":dict(summary),
            "direct_screens":all_rows,"classes":entries}

if __name__=="__main__":
    d=Path(sys.argv[1])
    for s in (54001,54007):
        p=d/f"old-pilot-census-{s}.json"
        if p.exists():raise ValueError("preserve earlier audit")
        x=census(s,d);write(p,x);print(s,x["counts"],flush=True)
