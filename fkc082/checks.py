"""Reconstruct decisions and counts separately from the actual one-step interpreter."""
from collections import Counter
from fkc045 import verify as V
from fkc053.verify import need


def pair(a,b):
    f=V.norm_law(a,b);r=V.norm_law(b,a)
    return min(V.key(f[0],f[1]),V.key(r[0],r[1]))


def equal_spelling(k,t):
    return pair(*V.parse_key(k))==pair(*map(V.T,t))


def linked(w,b):
    q=b["receipt"]
    if q["lane"]=="revision":
        e=q["applied_to"]
        if e is None:return False
        need(e["key"]==q["parents"][0] and e["event"]<q["event"],"unbound edit")
    else:e=q
    return e["lane"]=="expand" and e["source"]=="crit_pair" and e["parents"]==w["parents"] and e["explicit"]==[0,1] and equal_spelling(e["key"],w["first"])


def check_trials(w,r,b,t):
    need(len(t)>0,"missing closed test")
    names=sorted(V.tvars(V.T(w["source"])));order=r["input_order"];n=len(order)
    for i,q in enumerate(t):
        need(q["offset"]==i and i<n,"input schedule")
        mapping=dict(zip(names,(order+order)[i:i+len(names)],strict=True))
        s=V.subst(V.T(w["sinks"][b["side"]]),mapping);u=V.subst(V.T(w["sinks"][1-b["side"]]),mapping)
        y=q["step"];ok=bool(y and y["key"]==b["key"] and y["result"]==V.J(u) and s!=u and q["before"]==[None,None] and q["target"] is None)
        need(ok==q["success"] and (not ok or i+1==len(t)),"inconsistent ground witness")
    need(t[-1]["success"] or len(t)==n,"unsearched named assignments")
    return t[-1]["success"]


def score(row,cases,current,balance,fresh,already):
    on=set(current);new=set(fresh);prior=set(already)
    need(len(on)==len(current) and not new&prior and on-prior==new and on.isdisjoint(balance),"wrong exposure")
    old_bal={pair(*V.parse_key(k)) for k in row["balanced"]};now_bal={pair(*V.parse_key(k)) for k in balance}
    count=Counter();sets={};reasons=Counter();keys=set();world1=[];world2=[];witnesses=set()
    def tag(name):count[name]+=1;sets.setdefault(name,set()).add(w["identity"])
    for i,(w,x) in enumerate(zip(row["inventory"]["forks"],cases,strict=True)):
        key=tuple(w["parents"]+[tuple(w["inner_site"])])
        need(key not in witnesses,"repeated overlap");witnesses.add(key)
        ident=pair(*map(V.T,w["sinks"]))
        need(x["index"]==i and x["identity"]==w["identity"]==ident and x["old_balanced"]==(ident in old_bal)
             and x["now_balanced"]==(ident in now_bal),"different target")
        needed=set(w["parents"])
        for z in w["continuations"]:needed.update(q["key"] for q in z)
        ok=needed<=on;tag("witnesses")
        need(sorted(needed-on)==x["lost"],"lost predecessor mismatch")
        if ok:tag("retained")
        if x["old_balanced"]:tag("balanced_before")
        if x["now_balanced"]:tag("balanced_after")
        if not x["old_balanced"] and x["now_balanced"]:tag("balance_appeared")
        ends=[];d=[]
        for a,y in enumerate(x["routes"]):
            n=y["steps"];v=y["terminal"]
            if v is not None:need(v==(n[-1]["result"] if n else w["sinks"][a]),"wrong new path endpoint")
            need(all(h["key"] in on for h in n),"unknown active step")
            ends.append(v);d.append(len(n))
        bounded=None in ends;joined=not bounded and ends[0]==ends[1]
        need(bounded==x["bounded"] and joined==x["same"],"wrong join")
        if bounded:tag("new_bounded")
        elif joined:
            tag("new_common_sink")
            if ok:tag("retained_common_sink")
        elif d==[0,0]:
            tag("both_still_stuck")
            if ok and x["now_balanced"] and not x["old_balanced"]:tag("retained_balance_only")
        else:tag("different_new_sinks")
        direct=joined and sum(d)==1;b=x["bridge"];h1=h2=closed=False
        need((b is not None)==direct,"missing direct step")
        if direct:
            tag("direct");j=d.index(1);z=x["routes"][j]["steps"][0];k=z["key"]
            need(b["key"]==k and b["side"]==j and b["first"]==(k in new)
                 and b["exact"]==(not z["position"] and equal_spelling(k,w["sinks"])),"wrong new step")
            receipt=b["receipt"]
            need(bool(receipt)==b["first"] and (not receipt or receipt["key"]==k)
                 and (bool(receipt) and linked(w,b))==b["same_overlap"],"overlap receipt")
            if not ok:reasons["lost_path"]+=1
            elif not b["first"]:reasons["existing_key"]+=1
            if ok and b["first"]:
                tag("retained_first_direct")
                need(b["proof"] in ["UNRESOLVED","DUAL"],"unassessed")
                if b["proof"]=="DUAL":
                    need(b["form"] is not None,"missing dual form")
                    h1=True;h2=b["exact"] and b["same_overlap"]
                    tag("H1");world1.append(i);keys.add(k)
                    if b["exact"]:tag("exact_key")
                    if b["same_overlap"]:tag("recorded_parents")
                    if h2:tag("H2");world2.append(i)
                    closed=check_trials(w,row,b,x["trials"])
                    if closed:tag("closed_H1")
                    if closed and h2:tag("closed_H2")
                else:reasons["censored"]+=1
            else:need(b["proof"]=="NOT_ELIGIBLE","scored ineligible step")
        need((h1,h2)==(x["H1"],x["H2"]) and bool(x["trials"])==h1,"incorrect vote")
    need(count["witnesses"]==row["inventory"]["counts"]["witnesses"] and len(sets.get("witnesses",set()))==row["inventory"]["counts"]["sink_pairs"]
         and count["direct"]==count["H1"]+sum(reasons.values()) and count["witnesses"]==sum(count[k] for k in
         ("new_bounded","new_common_sink","both_still_stuck","different_new_sinks")),"census inconsistency")
    return {"counts":dict(count),"distinct_pairs":{k:len(v) for k,v in sets.items()},
            "direct_without_credit":dict(reasons),"qualifying_keys":sorted(keys),"open":world1,"historical":world2}
