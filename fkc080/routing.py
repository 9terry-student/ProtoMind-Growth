"""Secondary detached priority readout on fixed spelling witnesses; never an online use."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.retrospective.splits import enter
from fkc079.observation import pack
from .checks import matches
from .coverage import assigned,distinct
from .future import sealed_bank
from .run import plan_for
from .schema import Archive
from .source import ROOT


def examine(p,r):
    rec,cp,history=assigned(p,r["seed"]);book=Archive(p,cp,history);cases=r["cases"]
    trials=[];group=defaultdict(list);seen=set();wins=set();stats=Counter()
    for h,z in enumerate(cases):
        if z["excluded"]:continue
        pair=tuple(z["pair"])
        for k,q in sorted(z["all_spellings"].items()):
            d,e=V.T(q["D"]),V.T(q["E"]);t=enter(d,e)
            need(k in book.held and matches(k,t,q["substitution"]) and
                 book.a.symbol(d)==pack(rec["forms"][pair[0]]) and book.a.symbol(e)==pack(rec["forms"][pair[1]]),
                 "unbound alternative factors")
            both=book.priority(t)
            selected=all(v["rule"]==k and v["exact"] and v["path"]==[] for v in both)
            trials.append({"row":h,"law":k,"decisions":both,"selected":selected})
            seen.add(h);stats["witnesses"]+=1
            if selected:
                wins.add(h);group[k].append(h);stats["same_rule_both"]+=1
            if all(v["exact"] for v in both):stats["any_rule_both"]+=1
    multiple=[]
    for k,indices in sorted(group.items()):
        if len(indices)<2:continue
        witness=None
        for i,j in combinations(indices,2):
            z=distinct(book.a,cases,i,j)
            if z is not None:witness=[i,j,z];break
        multiple.append({"key":k,"rows":indices,"different":witness})
    stats.update(eligible_routes_with_any_witness=len(seen),routes_with_selected_witness=len(wins),
                 selected_shared_families=sum(bool(a["different"]) for a in multiple))
    return {"seed":r["seed"],"table":digest(r),"trials":trials,"shared":multiple,"counts":dict(stats)}


def validate(r,q):
    need(r["seed"]==q["seed"] and q["table"]==digest(r),"wrong priority population")
    expected=[(i,k) for i,z in enumerate(r["cases"]) if not z["excluded"] for k in sorted(z["all_spellings"])]
    need([(x["row"],x["law"]) for x in q["trials"]]==expected,"priority population incomplete")
    seen=set();wins=set();links=defaultdict(list);n=0;any_use=0
    for t in q["trials"]:
        a=t["decisions"];i=t["row"];k=t["law"];seen.add(i)
        need([z["input"] for z in a]==r["book"]["example_indices"] and
             t["selected"]==all(z["rule"]==k and z["exact"] and z["path"]==[] for z in a),"invalid priority")
        if t["selected"]:wins.add(i);links[k].append(i);n+=1
        if all(z["exact"] for z in a):any_use+=1
    c=q["counts"]
    need([len(seen),len(wins),len(expected),n,any_use]==[c.get(b,0) for b in ("eligible_routes_with_any_witness","routes_with_selected_witness","witnesses","same_rule_both","any_rule_both")]
         and {k:ids for k,ids in links.items() if len(ids)>1}=={x["key"]:x["rows"] for x in q["shared"]}
         and sum(bool(a["different"]) for a in q["shared"])==c["selected_shared_families"],"priority accounting")
    return True


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");x=a.parse_args()
    p=plan_for(x.cohort);z=sealed_bank(p);out=[]
    for r in z["results"]:
        q=examine(p,r);validate(r,q);out.append(q);print(r["seed"],q["counts"],flush=True)
    write(ROOT/"results"/(x.cohort+"_routing.json"),out)
