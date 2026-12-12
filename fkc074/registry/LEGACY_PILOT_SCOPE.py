"""Diagnostic on already locked archived 073 pilots, not a new learning run or 074 outcome."""
from fkc074.bank import historical_plan,previous,ZipFile,member,Counter,ROOT,json
from protomind_core.sk_engine import eval_demand,expr_from_json,key_to_json
p=historical_plan("pilot")
data=json.loads((ROOT.parent/"fkc073/results/pilot_verification.json").read_bytes())
for row in data["lineages"]:
    s=row["seed"];old,path,receipt,state=previous(p,s)
    tagged={(x["actual_origin_feedback"]["exact_raw_application"][1],x["actual_origin_feedback"]["exact_raw_application"][2]) for x in row['detached']['certified_new_feedback_ground_births']}
    origin={(x["actual_origin_feedback"]["exact_raw_application"][1],x["actual_origin_feedback"]["exact_raw_application"][2]) for q in row['detached']['primary_verified_chains'] for r in q['qualified_feedback_support_roles'] for j,ground,x in r['linked']}
    acc=Counter();work=[]
    def atom(a):return ("D",a) if a>1 else ("S" if a==1 else "K")
    with ZipFile(path) as z:
        cp=member(z,receipt,f"{s}/shared-P240.checkpoint.json.gz")[0]["final_checkpoint"]
        rules=[expr_from_json(q) for q in cp["id_rules"]]
        for t in old["blocks"]:
            tr=member(z,receipt,f"{s}/shared-P{t}.trace.json.gz")[0]
            for qs in tr["law_provenance"]["feedback"].values():
                for e in qs:
                    f,a,b=e["fi"],e["ai"],e["resolved_eid"]
                    ok,reason,arity,raw,canon,steps,visits,ea,ca=eval_demand((atom(f),atom(a)),rules=rules,need_raw=True,**cp['config']['limits'])
                    if ok:assert key_to_json((arity,canon))==cp["id_key"][b]
                    status="ok" if ok else str(reason)
                    acc[status]+=1;acc[e["resolution_kind"]+"_"+status]+=1
                    if (f,a) in tagged:acc["ground_"+status]+=1
                    if (f,a) in origin:acc["qualifier_"+status]+=1
                    work.append(ea+ca)
    print(s,dict(acc),sum(work),max(work),flush=True)
