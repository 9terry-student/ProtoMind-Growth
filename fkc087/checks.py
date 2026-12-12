"""Decision layer: rederive class membership, opening times and ground coverage from receipts."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import substitute
from fkc086.retrospective.initial import FLIP


def primitive_obstruction(form):
    v=form
    while v[0]=="L":v=v[1]
    while v[0]=="A":v=v[1]
    return v[0]=="B"


def early(data):
    labels=data["items"];names=data["names"];K,S=data["primitive_indices"]
    need(S==K+1 and names[:2]==[K,S] and names[2:]==[z["tool_idx"] for z in data["p1"]] and
         all(z["period_added"]==1 and z["verify_status"]=="PROVED" for z in data["p1"]) and
         len(labels)==sum((len(names)*2)**j for j in range(3)) and
         len({tuple(map(tuple,w)) for w,l,h in labels})==len(labels),"earlier language coverage")
    choices=[]
    for w,l,h in labels:
        need(len(w)<=2 and all(d in ("L","R") and m in names for d,m in w) and
             (l=="TURN")== (h==digest(FLIP)) and (l=="UNKNOWN")== (h is None),"alphabet or turn")
        if l=="TURN":
            need(any(m<K for d,m in w),"primitive impossibility violated")
            choices.append(w)
    need(data["vote"]==bool(choices) and data["first_turn"]==(choices[0] if choices else None)
         and (not choices or data["check"]["matches"]>0),"wrong earlier decision")
    return bool(choices)


def distinct(comparison,n,unknown):
    rows=comparison["inputs"];values={j:h for j,h,v in rows}
    need(len(rows)==len(values) and all(digest(v)==h for j,h,v in rows),"ground value changed")
    covered=set()
    for t,i,h in comparison["by_comparator"]:
        need(0<=t<n and t not in covered and i in values and values[i]!=h,"invalid separation")
        covered.add(t)
    need(set(range(n))-covered==set(comparison["unseparated_live"]) and
         comparison["unresolved_old_symbolic"]==unknown and comparison["outputs"]==len(set(values.values())),"coverage")
    success=not unknown and len(covered)==n and len(set(values.values()))>=2
    need((comparison["status"]=="SEPARATED")==success,"separation decision")
    return success,values


def compiled(script,earlier,values,label):
    if script["status"]!="VERIFIED":
        need(not script["concrete"] and script["status"] in ("NO_TURN","UNKNOWN"),"unverified program")
        return False
    front=earlier["first_turn"];code=script["program"];record=script["certification"]
    need(script["meaning"]==label and front and list(map(tuple,code[:len(front)]))==list(map(tuple,front))
         and all(d in ("L","R") and i in earlier["primitive_indices"] for d,i in code[len(front):])
         and len(code)==script["letters"]==len(front)+3*record["closed_leaves"]-2,"not implemented in P1 language")
    answers={}
    for i,v in script["ground"]:
        need(i in values and (v=="UNKNOWN" or v==values[i]),"program did not agree on probe")
        if v!="UNKNOWN":answers[i]=v
    n=len(set(answers.values()))
    need(n==script["ground_answers"] and script["concrete"]==(n>=2),"wrong ground status")
    return n>=2


def score(r,t):
    onset=early(r["earliest"]);bank={};unknown=0
    for register in (r["register"],t["interim"]):
        unknown+=len(register["unknown"])
        for z in register["live_representatives"]:bank.setdefault(z[0],True)
    end=set(t["later_active"]);sleep=set(t["later_dormant"])
    need(not end&sleep and end==set(t["terminal"]["active_red"]+t["terminal"]["balanced"]) and
         digest(list(bank))==t["live_order"] and t["counts"]["compared_live"]==len(bank) and
         t["vocabulary"]==r["tool_eids"],"earlier class register or state mismatch")
    rows=t["expansions"];chosen=[];seen=set();counts=Counter(t["counts"])
    need([e["ordinal"] for e in rows]==list(range(1,len(rows)+1)),"changed native order")
    for x in rows:
        label=x.get("class");tag=x["status"]
        need(x["active"]==(x["key"] in end) and x["dormant"]==(x["key"] in sleep),"wrong persistence")
        if tag in ("EARLIER_FORM","REPEATED_FORM","SELECTED","OUTSIDE_CAP"):
            desired=("EARLIER_FORM" if label in bank else "REPEATED_FORM" if label in seen else
                     "SELECTED" if len(chosen)<r["screen_limit"] else "OUTSIDE_CAP")
            need(tag==desired and x["slots"] and label and x["key"] not in r["origins"],"screen change")
            if label not in bank:seen.add(label)
            if tag=="SELECTED":chosen.append(x)
    hits=[];exact=[]
    need(len(chosen)==len(t["tests"]),"missing case")
    for i,(x,y) in enumerate(zip(chosen,t["tests"],strict=True)):
        ev=y["first"];label=x["class"];expr=list(map(V.T,y["open_inputs"]))
        need(y["ordinal"]==x["ordinal"]==ev["ordinal"] and ev["event"]==x["event"]
             and ev["lane"]=="expand" and ev["key"]==x["key"] and ev["parents"]==x["parents"]
             and list(map(substitute,V.parse_key(ev["key"])))==expr and digest(y["meaning"])==label
             and [j for j,k,a in y["origins"]]==x["slots"] and
             all(j in ev["explicit"] and ev["parents"][j]==k and r["origins"][k]==a and a[0]<=r["period"]
                 for j,k,a in y["origins"]),"missing inherited receipt")
        sep,values=distinct(y["contrast"],len(bank),unknown)
        need([z["side"] for z in y["programs"]]==sorted((0,1),key=lambda k:(V.size(expr[k]),k)),"side selection")
        passed=[compiled(z,r["earliest"],values,label) for z in y["programs"]]
        bound=primitive_obstruction(y["meaning"]);need((x["head"]=="BOUND")==bound,"head discrepancy")
        counts["separated"]+=int(sep);counts["encoded_both"]+=int(all(passed))
        counts["compiled_concrete_sides"]+=sum(passed)
        if sep and any(passed):
            hits.append(i);counts["active_success"]+=int(x["active"]);counts["dormant_success"]+=int(x["dormant"])
            if bound:exact.append(i)
    counts.update(all_expansions=len(rows),new_observed_forms=len(seen),selected=len(chosen),confirmed=len(hits),primitive_obstruction=len(exact))
    return {"H1":onset,"H2":bool(hits),"hits":hits,"outside_primitive":exact,"counts":dict(counts)}
