"""Fixed votes and independent accounting of each mathematical interpretation."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc088.sampling import symbols


def support(normal):
    q=[normal];out=set()
    while q:
        h=q.pop()
        if h[0]=="F":out.add(h[1])
        elif h[0]=="A":q.extend(h[1:])
        elif h[0]=="L":q.append(h[1])
        else:need(h[0]=="B","not a normal form")
    return out


def status(row):
    a,l,r,b=row["views"]
    if None in a:return "UNRESOLVED_ACTUAL"
    need(a[0]==a[1],"false observation")
    if not support(a[0]):return "CONSTANT"
    if None in l+r:return "UNRESOLVED_MODELS"
    if l[0]==l[1] or r[0]==r[1]:return "ALTERNATIVE_SURVIVES"
    if None in b:return "SPLIT_UNRESOLVED_RIGID"
    if b[0]!=b[1]:return "SPLIT_DEPENDS_ON_OTHERS"
    if not (support(b[0]) & {row["margin"]+i for i in row["other"]}):return "SPLIT_NO_LIVE_OTHER"
    return "SPLIT_UNIVERSAL"


def score(r,t):
    v=r["self"];need(digest(v)==t["preceding"]==r["seal"],"changed comparison")
    ids={x["f"]:x for x in v["tests"] if x["status"]=="IDENTIFIED"}
    hits=[];strong=[];c=Counter()
    c["selected_names"]=len(v["tests"]);c["identified"]=len(ids);c["fresh_shape_events"]=len(t["first_shapes"])
    c["expansion_slot_uses"]=len(t["direct"]);c["all_expansions"]=t["all_expansions"]
    active=set(r["active_red"]+r["balanced"]);online=set(r["online"])
    for row in v["index"]:
        for label in ["all","active","online"]:c[label+"_complete"]+=int(bool(row[label]))
    for test in v["tests"]:
        f=test["f"];label=test["status"];c["solution_"+label]+=1
        if f not in ids:continue
        a,b=test["pair"];laws={a[1],b[1]}
        need(len(laws)==2 and max(a[0],b[0])<=r["period"] and len({digest(n) for n in test["values"]})==3,
             "bad ambiguity record")
        c["selected_active"]+=int(laws<=active);c["selected_online"]+=int(laws<=online)
        c["not_in_atomic_closure"]+=int(f not in v["atomic"])
        c["self_first" if a[0]<b[0] else "recursive_first" if a[0]>b[0] else "same_period"]+=1
    dest=t["terminal"];end=set(dest["active_red"]+dest["balanced"]);sleep=set(t["terminal_dormant"])
    need(not end&sleep and set(dest["online"])<=end,"bad terminal state")
    expected=[];last=0;attempts=0
    for j,k in t["first_shapes"]:
        need(j>last,"earlier event after later one");last=j
        sides=V.parse_key(k);syms=symbols(sides)
        if sides[0]==sides[1] or not all(V.tvars(u) for u in sides) or not syms<=set(range(len(r["tool_eids"]))):continue
        for f in sorted(ids.keys()&syms):expected.append((j,k,f))
    need(len(t["tests"])==len(expected),"unaccounted open occurrence")
    for row,(j,k,f) in zip(t["tests"],expected,strict=True):
        pair=V.parse_key(k)
        need((row["event"],row["key"],row["name"])==(j,k,f) and row["other"]==sorted(symbols(pair)-{f}) and
             row["margin"]==1+max(V.tvars(pair[0])|V.tvars(pair[1])) and
             row["active"]==(k in end) and row["dormant"]==(k in sleep),"incorrect incidence")
        state=status(row);need(state==row["status"],"different alternative verdict")
        c[state]+=1;c["tested"]+=1
        if state.startswith("SPLIT_"):
            hits.append([j,f]);c["separated"]+=1;c["separated_"+row["lane"]]+=1
            c["any_selected_parent"]+=int(bool(row["direct_parent"]))
            c["active_separated"]+=int(k in end);c["dormant_separated"]+=int(k in sleep)
            c["online_separated"]+=int(k in dest["online"])
        if state=="SPLIT_UNIVERSAL":strong.append([j,f])
        record=row["other_omission"]
        if state=="SPLIT_DEPENDS_ON_OTHERS" and attempts<4:
            attempts+=1;c["other_tested"]+=1
            need(record is not None,"skipped bounded diagnostic")
            universe=[(i,x) for i in row["other"] for x in ("I","K","S")]
            trial=record["tried"];w=record["witness"]
            need([(i,x) for i,x,_ in trial]==universe[:len(trial)],"changed diagnostic order")
            if w:
                i,x,alt=w
                need(trial[-1]==[i,x,"FALSE"] and i!=f and i in row["other"] and
                     None not in alt and alt[0]!=alt[1],"invalid second-name countermodel")
                c["other_separated"]+=1
            else:need(len(trial)==len(universe) and all(a[2]!="FALSE" for a in trial),"unreported countermodel")
        else:need(record is None,"additional unspecified diagnostic")
    c["distinct_test_events"]=len({a[0] for a in expected});c["distinct_split_events"]=len({a[0] for a in hits})
    return {"H1":bool(ids),"H2":bool(hits),"H3":bool(strong),"hits":hits,"universal":strong,"counts":dict(c)}
