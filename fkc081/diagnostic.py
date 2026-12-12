"""Follow the known general/specific family separately; no votes from this history."""
from collections import Counter,defaultdict
import json
from fkc053.verify import need
from fkc058.run import write
from .future import require_bank
from .run import plan_for
from .source import ROOT


def summarize(r,f):
    status=defaultdict(Counter);successful=defaultdict(set);exp=defaultdict(set);newchild=defaultdict(set);active=defaultdict(set)
    seen={};used=f["matched_feedback"];w=f["watch"]
    need(r["watch"]=={k:v["role"] for k,v in w.items()} and r["seed"]==f["seed"]==54139,"wrong diagnostic")
    for k,q in w.items():
        g=q["role"];c=status[g];c["initial_targets"]+=1
        need(q["snapshot"]==(k in r["online"]) and q["at_entry"]==(k in r["active_red"] or k in r["balanced"]),"changed prior")
        ids=sorted(int(i) for i,z in used.items() if any(a["key"]==k for a in z["active_native_rules"]))
        need(ids==q["feedback"] and (not ids or q["snapshot"]),"incorrect applied rules")
        successful[g].update(ids)
        for field in ("snapshot","at_entry","explicit","active_after","online_after"):c[field]+=int(q[field])
        for row in q["slots"]:
            position=(row["position"],row["slot"]);need(position not in seen,"duplicate receipt")
            seen[position]=k;c[row["lane"]+"_roles"]+=1
            if row["lane"]=="revision":c[row["role"]]+=1
            if row["lane"]=="expand" and row["inherited"]:
                need(row["explicit"] and q["at_entry"] and q["explicit"] and row["context"] is not None,"context mismatch")
                c["inherited_slots"]+=1;exp[g].add(row["position"])
                if row["fresh_key"]:
                    newchild[g].add(row["child"])
                    if row["active_after"]:active[g].add(row["child"])
    need(set().union(*successful.values())==set(map(int,used)),"missing successful rows")
    for g,c in status.items():
        c["successful_rows"]=len(successful[g]);c["inherited_expansions"]=len(exp[g]);c["children_absent_before"]=len(newchild[g])
        c["such_children_active"]=len(active[g])
    return {"seed":r["seed"],"by_role":dict(status),"specific_and_general_shared_expansions":sorted(exp["general"]&exp["specific"]),
            "specific_and_general_shared_feedback":sorted(successful["general"]&successful["specific"]),
            "new_children_of_general":sorted(newchild["general"]),"new_children_of_specific":sorted(newchild["specific"])}


if __name__=="__main__":
    p=plan_for("confirmatory");s=p["diagnostic_seed"]
    doc=json.loads((ROOT/"results/confirmatory_verification.json").read_bytes())
    x,=(u for u in doc["lineages"] if u["seed"]==s)
    z=summarize(require_bank(p,s),x["future"])
    write(ROOT/"results/confirmatory_diagnostic.json",z);print(z["by_role"])
