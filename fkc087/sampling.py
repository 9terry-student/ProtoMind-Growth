"""Observe return values after the real expansion. No code is provided to acquisition."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc077.space import substitute,only_named,free
from .turn import encode,finite,head


def extract(p,r,alg,log,old,prior,start,end,events):
    j=str(p["periods"]);cycle=log["audit"][j]["cycle"];rel=log["relations"][j]
    source=log["constructor_inputs_exact"][j]
    context={raw(h) for kind in ("red","bal") for h in source[kind]}
    carry=set(cycle["carried_in_keys"]);sleep=set(cycle["dormant_out_keys"])
    need(start==carry and context==set(cycle["expansion_input_keys"]) and not sleep&end,"boundary mix")
    pre=context|start|set(cycle["dormant_in_keys"])|set(cycle["base_keys"])|{e["child"] for e in rel["events"] if e["lane"]=="extract"}
    inherited=old.keys()&carry&context
    _,_,interim=alg.book(pre-prior)
    bank={}
    for table in (r["register"],interim):
        for label,t,method,k in table["live_representatives"]:
            bank.setdefault(label,(V.T(t),method,k))
    live=list(bank);censored=r["register"]["unknown"]+interim["unknown"]
    stats=Counter(prior_live=r["register"]["counts"]["live"],compared_live=len(live),prior_unresolved=len(censored),
                  pre_added=len(pre-prior),old_inputs=len(inherited))
    judgments=[];seen={};tests=[]
    for step,ev in enumerate(rel["events"],1):
        if ev["lane"]!="expand":continue
        k=ev["child"];middle=events[k]
        actual,=(u for u in middle if u["event"]==step)
        roles=[i for i in actual["explicit"] if ev["parents"][i] in inherited]
        row={"ordinal":actual["ordinal"],"event":step,"key":k,"parents":ev["parents"],"slots":roles,
             "active":k in end,"dormant":k in sleep}
        judgments.append(row)
        if not roles:row["status"]="NO_OLD_INPUT";continue
        if k in prior or k in pre:row["status"]="ALREADY_NAMED";continue
        l,h=V.parse_key(k)
        if l==h or not (V.is_app(l) and V.is_app(h)) or not V.tvars(l) or not V.tvars(h) or len(V.tvars(l)|V.tvars(h))!=1:
            row["status"]="NOT_UNARY";continue
        if not only_named(l,alg.k) or not only_named(h,alg.k):
            row["status"]="LATER_VOCABULARY";continue
        sides=(substitute(l),substitute(h));v,w=map(alg.symbol,sides)
        if v is None or w is None:row["status"]="UNRESOLVED";continue
        need(v==w,"unequal proof sides");row["class"]=label=digest(v)
        if not free(v):row["status"]="CONSTANT";continue
        if label in bank:row["status"]="EARLIER_FORM";continue
        if label in seen:
            need(seen[label]==v,"new digest collision")
            row["status"]="REPEATED_FORM";continue
        seen[label]=v;row["head"]=head(v)
        if len(tests)>=p["witness_cap"]:row["status"]="OUTSIDE_CAP";continue
        row["status"]="SELECTED";contrast=alg.separate(sides,bank,live,censored)
        # Rank sides by the size of the observed expression, never by ease of normalization.
        order=sorted((0,1),key=lambda i:(V.size(sides[i]),i))
        scripts=[]
        for i in order:
            rec=encode(alg,sides[i],r["earliest"],p);rec["side"]=i
            rec["concrete"]=finite(alg,sides,rec,contrast)
            scripts.append(rec)
        tests.append({"ordinal":row["ordinal"],"first":actual,"meaning":v,"open_inputs":list(map(V.J,sides)),
                      "origins":[[i,ev["parents"][i],old[ev["parents"][i]]] for i in roles],
                      "contrast":contrast,"programs":scripts})
    stats.update("result_"+q["status"] for q in judgments)
    stats.update("new_head_"+head(v) for v in seen.values())
    need(len(judgments)==len(log["calls"][j]["events"]),"incomplete expansion")
    return {"interim":interim,"pre":sorted(pre-prior),"counts":dict(stats),"live_order":digest(live),
            "expansions":judgments,"tests":tests,"later_active":sorted(end),
            "later_dormant":sorted(sleep),"vocabulary":list(alg.ids[:alg.k])}
