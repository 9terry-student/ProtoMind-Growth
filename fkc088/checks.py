"""Separate traversal of earlier slots and individual proof certificates, then fixed decisions."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import free
from .second import ALT,rewrite,support


def tokens(key):
    def mark(t,env):
        if type(t) is int:return [t+1]
        if V.is_var(t):return [env.setdefault(t,-1-len(env))]
        return [0]+mark(t[0],env)+mark(t[1],env)
    def orient(x,y):
        env={}
        return tuple(mark(x,env)+mark(y,env))
    l,r=V.parse_key(key)
    return min(orient(l,r),orient(r,l))


def audit_screen(r,t,old,prior,pre,context):
    initial={tokens(k) for k in prior|pre};need(len(initial)==t["earlier_and_pre"],"different prior shapes")
    seen=set()
    for rec in t["screen"]:
        k=rec["key"];code=tokens(k)
        need(rec["fresh"]==(code not in initial and code not in seen),"changed freshness")
        seen.add(code)
        need([j for j,v in enumerate(rec["parents"]) if v in context]==rec["explicit"],"different input positions")
        if rec["younger"]:
            partner=rec["parents"][1-rec["slot"]]
            need(rec["younger"]==old.get(partner,t["first_extract"].get(partner)),"different younger support")
    return True


def exact_bridge(q,target,parents):
    if q is None:return False
    i=q["from"];j=q["first"];a,b=q["positions"];middle=V.T(q["middle"])
    need(i in (0,1) and j in (0,1) and middle not in target,"invalid intermediate")
    rewrite(target[i],middle,a[0],parents[j],a[1])
    rewrite(middle,target[1-i],b[0],parents[1-j],b[1])
    return True


def report_model(h,kept,dropped,child):
    if h["witness"] is None:
        need(h["status"] in ("NO_WITNESS","UNKNOWN") and all(z[2]!="SEPARATED" for z in h["trials"]),"missing countermodel")
        return False
    j,label,pair,omitted=h["witness"]
    need(h["status"]=="SEPARATED" and h["trials"][-1]==[j,label,"SEPARATED"] and label in ALT
        and not any(j in support(v) for eq in kept for v in eq) and
        all(any(j in support(v) for v in eq) for eq in (dropped,child))
        and digest(pair[0])!=digest(pair[1]) and digest(omitted[0])!=digest(omitted[1]),"invalid omission record")
    return True


def decide(r,t,row,rec):
    i=row["slot"];j=row["role"];ps=row["parents"];anchor=ps[i];partner=ps[1-i]
    basis=[V.parse_key(k) for k in t["anchor_keys"]]
    child=V.parse_key(row["key"]);extra=V.parse_key(partner)
    need(rec["ordinal"]==row["ordinal"] and rec["role"]==j and row["slots"]==[i] and
         ps[i]==t["anchor_keys"][j] and partner not in t["anchor_keys"] and
         row["source"]=="crit_pair" and row["explicit"]==[0,1] and row["fresh"]
         and anchor in r["origins"] and r["origins"][anchor][0]<row["younger"][0]<=r["period"]+4
         and (row["younger"][0]<=r["period"] or (row["younger"][1]=="extract" and row["younger"][3]<row["event"]))
         and all(V.tvars(x) for x in child) and any(V.tvars(x) for x in extra),"wrong source, age or direction")
    derivation=exact_bridge(rec["bridge"],child,ps)
    if rec["meaning"] is None:label="UNKNOWN_OPEN"
    elif not free(rec["meaning"]):label="CONSTANT"
    elif not derivation:label="NO_TWO_STEP"
    else:
        h,g=rec["models"]
        first=report_model(h,basis,extra,child)
        second=report_model(g,basis[:j]+basis[j+1:]+[extra],basis[j],child)
        need([i for i,x in rec["answers"]]==r["input_order"][:len(rec["answers"])],"noncanonical ground order")
        answers={digest(x) for i,x in rec["answers"] if x is not None}
        if len(answers)<2:label="GROUND_UNRESOLVED"
        elif first and second:label="VERIFIED"
        else:label="NO_DOUBLE_MODEL"
    need(rec["status"]==label,"incorrect developmental result")
    return label


def score(r,t):
    h=r["basis"];cert=h["certificate"]
    need(h["digest"]==digest([h["levels"],cert]) and h["vote"]==bool(cert and all(cert["countermodels"])),"changed earlier assessment")
    chosen=h["levels"]["active"]["choice"] if h["vote"] else []
    need(chosen==t["anchor_keys"] and t["vocabulary"]==r["tool_eids"] and t["budget"]==r["screen_limit"]
         and (not chosen or [z[0] for z in cert["sources"]]==chosen),"different roles")
    active=set(t["terminal_active"]);sleep=set(t["terminal_dormant"]);term=t["terminal"]
    need(not active&sleep and active==set(term["active_red"]+term["balanced"]),"different terminal cohort")
    data=t["screen"];q=[];counts=Counter()
    counts["history_template"]=int(bool(h["levels"]["history"]["choice"]))
    counts["online_template"]=int(bool(h["levels"]["online"]["choice"]))
    counts["active_template"]=int(bool(h["levels"]["active"]["choice"]))
    counts["present_at_constructor"]=sum(t["in_constructor"])
    counts["active_after"]=len(set(chosen)&active)
    for j,row in enumerate(data,1):
        k=row["key"];label=row["status"];ps=row["parents"]
        slots=[x for x,v in enumerate(ps) if v in chosen and x in row["explicit"]]
        need(row["ordinal"]==j and row["active"]==(k in active) and row["dormant"]==(k in sleep)
             and row["slots"]==slots and bool(slots)==(label!="NO_SOURCE"),"altered return")
        counts.update(["all_expansions","result_"+label])
        if slots:
            counts["with_source"]+=1
            for i in slots:counts["uses_"+"BGWK"[chosen.index(ps[i])]]+=1
        if row["younger"] is not None:counts["with_younger"]+=1
        if label in ("SELECTED","OUTSIDE_CAP"):
            need((label=="SELECTED")== (len(q)<t["budget"]),"changed native order")
            q.append(row)
    hits=[];selected=q[:t["budget"]];counts["eligible"]=len(q);counts["tested"]=len(selected)
    need(len(selected)==len(t["tests"]),"missed a selection")
    for row,rec in zip(selected,t["tests"],strict=True):
        status=decide(r,t,row,rec);counts["test_"+status]+=1
        if rec["bridge"]:counts["derived"]+=1
        for j,z in enumerate(rec["models"]):
            counts[f"model_{j+1}"]+=int(z["status"]=="SEPARATED")
        if status=="VERIFIED":
            hits.append(row["ordinal"]);counts["confirmed"]+=1
            counts["confirmed_active"]+=int(row["active"]);counts["confirmed_dormant"]+=int(row["dormant"])
            counts["confirmed_online"]+=int(row["key"] in term["online"])
            counts["same_review_partner"]+=int(row["younger"][0]>r["period"])
            counts["source_"+"BGWK"[row["role"]]]+=1
    return {"H1":h["vote"],"H2":bool(hits),"hits":hits,"counts":dict(counts)}
