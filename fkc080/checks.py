"""Independent readback of route membership, witnesses, priority and the per-world decision."""
from collections import Counter,defaultdict
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.retrospective.splits import enter
from fkc077.space import X
from .source import PREVIOUS


def matches(k,t,sub):
    a,b=V.parse_key(k);z={int(x):V.T(u) for x,u in sub.items()}
    return len(z)>=2 and V.tvars(a)==set(z) and V.subst(a,z)==t and V.is_var(b) and V.subst(b,z)==X and any(not V.is_var(v) for v in z.values())


def readback(r,exclusion):
    rows=r["cases"];book=r["book"];info=book["recorded_rules"];stats=Counter()
    need(len(rows)==len({tuple(v["pair"]) for v in rows})==r["fixed_positive_count"],"missing or duplicated route")
    groups=defaultdict(lambda:defaultdict(list))
    for i,q in enumerate(rows):
        t=enter(V.T(q["D"]),V.T(q["E"]))
        need(q["excluded"]==(exclusion==[r["seed"],*q["pair"]]) and all(matches(k,t,sub) for k,sub in q["canonical_substitutions"].items()),"wrong held-out case or substitution")
        canonical={k for k in q["canonical_substitutions"] if info[k]["general_verified"]}
        act={k for k in canonical if info[k]["active"]};prior=canonical-act
        need(sorted(act)==q["active"] and sorted(prior)==q["prior_only_rules"] and act<=q["all_spellings"].keys(),"canonical count discrepancy")
        for k,case in q["all_spellings"].items():
            need(info[k]["active"] and info[k]["general_verified"] and matches(k,enter(V.T(case["D"]),V.T(case["E"])),case["substitution"]),"invalid variant witness")
        priority=q["priority"]
        need([z["input"] for z in priority]==book["example_indices"] and len(set(book["example_indices"]))==2,"changed ground examples")
        sel=sorted(k for k in act if all(z["exact"] and z["rule"]==k and z["path"]==[] for z in priority))
        need(q["same_selected"]==sel,"priority disagreement")
        if q["excluded"]:stats["held_out"]+=1;continue
        stats["eligible"]+=1;stats["active"]+=int(bool(act));stats["only_past"]+=int(not act and bool(prior))
        stats["any_prior"]+=int(bool(canonical));stats["variant_active"]+=int(bool(q["all_spellings"]))
        stats["selected_both"]+=int(bool(sel));stats["direct_ground_both"]+=int(all(z["exact"] for z in priority))
        stats["constant_lift"]+=int(q["constant_width"] is not None)
        stats["active_lift" if q["constant_width"] is not None else "active_other"]+=int(bool(act))
        stats["variant_spellings"]+=q["spellings"]
        for field in ("active","all_spellings","same_selected"):
            for k in q[field]:groups[field][k].append(i)
    for field in ("active","all_spellings","same_selected"):
        members={k:v for k,v in groups[field].items() if len(v)>1};entries=r["families"][field]
        need(members=={z["rule"]:z["row_indices"] for z in entries} and len(entries)==len(members),"group coverage")
        count=0
        for z in entries:
            if z["first_distinction"] is None:continue
            i,j,(role,n,h,t)=z["first_distinction"]
            need(i in z["row_indices"] and j in z["row_indices"] and i<j and role in ("D","E") and
                 rows[i]["pair"][int(role=="E")]!=rows[j]["pair"][int(role=="E")] and type(n) is int and n>=0 and
                 len(h)==len(t)==64 and h!=t,"bad concrete distinction")
            count+=1
        stats[field+"_families"]=count;stats[field+"_sharing_without_witness"]=len(entries)-count
    stats["unknown_rules"]=sum(not x["general_verified"] for x in info.values())
    return {"counts":dict(stats),"H1":bool(stats["active_families"])}
