"""Independent certificate checks and explicit denial of omissions or censored positives."""
from collections import Counter
from fkc047.observe import digest
from fkc053.verify import need


def coverage(a,record):
    old=record["live_representatives"];k=len(record["old_tool_eids"])
    need(record["counts"]["live"]==len(old)==len({q[0] for q in old}) and
         a["unresolved_old_symbolic"]==len(record["unknown"])==record["counts"]["symbolic_unknowns"],"changed comparison set")
    labels={i:u for i,u,v in a["inputs"]}
    need(len(labels)==len(a["inputs"]) and all(type(i) is int and 0<=i<k and u==digest(v) for i,u,v in a["inputs"])
         and len(set(labels.values()))==a["outputs"] and not set(a["input_censored"])&labels.keys(),"bad target evaluations")
    answered=set()
    for j,i,r in a["by_comparator"]:
        need(type(j) is int and 0<=j<len(old) and j not in answered and i in labels
             and isinstance(r,str) and len(r)==64 and r!=labels[i],"non-witness")
        answered.add(j)
    remain=[j for j in range(len(old)) if j not in answered]
    need(remain==a["unseparated_live"],"missing prior class")
    status="SEPARATED" if not remain and not record["unknown"] and len(set(labels.values()))>1 else "UNRESOLVED"
    need(a["status"]==status,"changed or censored answer")
    return status=="SEPARATED"


def audit(p,r):
    d=r["detached"];c=d["counts"];screen=d["screen"];selected=d["selected"];book=d["earlier_book"]
    need([z["ordinal"] for z in screen]==list(range(1,len(screen)+1)),"disordered tape")
    need(len(screen)==c.get("all_expand",0) and len(screen)==sum(v for k,v in c.items() if k.startswith("screen_")),"lost expansion")
    order=[e["ordinal"] for e in screen if e["status"] in ("SELECTED","BEYOND_CAP")]
    need(len(order)==c["new_symbolic_classes"] and [a["ordinal"] for a in selected]==order[:p["class_cap"]],"selective omission")
    observed=[]
    for z in selected:
        item=screen[z["ordinal"]-1]
        need(z["key"]==item["key"] and item["status"]=="SELECTED" and item["prior_explicit_roles"]
             and z["active_at_exit"]==item["active_at_exit"] and z["dormant_at_exit"]==item["dormant_at_exit"]
             and digest(z["meaning"])==item["meaning_sha256"] and all(
                 f["origin"][0]<=p["boundary"] and f["actual_context"] is not None
                 and item["ordered_parents"][f["role"]]==f["key"] for f in item["prior_explicit_roles"]),"bad carried evidence")
        if coverage(z["assessment"],book):observed.append(z)
    need(bool(observed)==d["H1"] and len(observed)==c["separated"] and
         sum(x["active_at_exit"] for x in observed)==c["separated_active"],"unsupported headline")
    return bool(observed)
