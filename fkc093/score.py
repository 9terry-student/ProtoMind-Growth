"""Assess observed questions, formation and use, without translating potential into discovery."""
from collections import Counter
from functools import lru_cache
from fkc045 import verify as V
from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import raw,kpair,need
from fkc065.ground import Ledger
from fkc070.bank import closed_values,closed_receipt
from fkc072.assay import replay_tree,replay_rewrite,counters
from fkc076.retrospective.bounded_beta import Referee

def used(old,doc,verified):
    cp=doc["state"];start=old["completed_periods"];end=cp["completed_periods"]
    ld=Ledger({start:old,end:cp},[start,end]);closed=closed_values(cp)
    ids=old["online_theory"]["teids"];terms=L.tool_terms(cp,ids)
    shots=verified["snapshots"];history=cp["joint_review"]["pages"]
    need(cp["online_theory"]["teids"]==ids and set(shots)=={str(t//4-1)for t in range(start,end+1,4)}
         and shots[str(start//4-1)]==old["online_law_snapshot"] and shots[str(end//4-1)]==cp["online_law_snapshot"],
         "changed alphabet, missing law epoch or altered boundary")
    for k,m in shots.items():
        tick=(int(k)+1)*4
        need(m["period"]==tick and m["source"]=="endogenous_unified" and m["tool_eids"]==ids
             and sorted(map(raw,m["laws"]))==sorted(history[int(k)]["held"][0]),"active law snapshot")
    last=-1;cum=counters(old);uses=[];cut=len(old["app_cache"]);bank=len(old["id_key"])
    paid=Counter()
    @lru_cache(maxsize=None)
    def check(i):
        _,a,b,c=closed_receipt(ld,i,closed)
        need(Referee(100000).run(("A",closed(a),closed(b)))==closed(c),"closed operation")
    for t in range(start+1,end+1):
        item=verified["periods"][str(t)]
        a,b=item["app"];f,g=item["bank"];counts=item["counter_delta"]
        hit=doc["feedback"].get(str(t),[]);summary=cp["period_logs"][t-1]
        need(a==cut<=b<=len(ld.rows) and f==bank<=g==summary["bank_size_cum"]
             and [a,b,f,g]==doc["periods"][str(t)] and counts[0]==summary["online_law_evals_saved_delta"]
             and counts[2]==summary["online_law_hits_delta"] and counts[:2]==[
                sum(r["resolution_kind"]==m for r in hit)for m in ("cached_shortcut","uncached_rewrite_exec")]
             and sum(counts[:2])==len(hit)<=counts[2],"incomplete raw exposure")
        cut=b;bank=g;cum=[x+y for x,y in zip(cum,counts,strict=True)]
        for h in hit:
            i,res=ld.pairs[h["fi"],h["ai"]]
            p=(t-1)//4-1;x=V.T(h["orig"]);y=V.T(h["rewritten"])
            need(a<=i<b and i>last and res==h["resolved_eid"] and h["period"]==t
                 and h["snapshot_idx"]==p,"misordered online use")
            ls=set();rs=set();snap=shots[str(p)];chosen=replay_rewrite(h,snap)
            need([replay_tree(j,ids,ld,i,ls) for j in x]==[h["fi"],h["ai"]] and
                 replay_tree(y,ids,ld,b if h["resolution_kind"]=="uncached_rewrite_exec" else i,rs)==res,
                 "incorrect trace or application")
            for j in ls|rs|{i}:check(j)
            keys=[]
            for j in chosen:
                r=snap["laws"][j]
                need(L.opens([r["lhs"],r["rhs"]],terms),"incorrect shortening law")
                keys.append(raw(r))
            last=i
            paid[h["resolution_kind"]]+=1
            uses.append({"period":t,"row":i,"rules":keys,"key":V.key(x,y),
                         "application":[h["fi"],h["ai"],res],"trace_sha":digest(h)})
    need(cut==len(ld.rows) and bank==len(cp["id_key"]) and cum==counters(cp),"truncated feedback")
    return uses

def exposure(old,doc,check):
    cp=doc["state"];t=old["completed_periods"]
    ids={blob(k):i for i,k in enumerate(cp["id_key"])}
    need(len(ids)==len(cp["id_key"]),"repeated code")
    rows={}
    for p in range(t+1,cp["completed_periods"]+1):
        a,b,_,_=doc["periods"][str(p)]
        for i in range(a,b):
            f,g,y=cp["app_cache"][i];rows[f,g]=(p,i,y)
    return ids,rows

def historical_first(cp):
    first={};records=[]
    for page in cp["joint_review"]["pages"]:
        tick=page["period"]
        for i,e in enumerate(page["receipts"]):
            first.setdefault(e["child"],(tick,i))
            records.append((tick,i,e))
    return first,records

def impacts(choice,active):
    original={(x["period"],x["slot"]):x for x in choice["execution"]}
    effects=[]
    for e in choice["effects"]:
        earlier=original[tuple(e["former"])]
        later=original[e["period"],e["slot"]]
        need(earlier["status"]=="COUNTEREXAMPLE" and earlier["period"]<e["period"]
             and earlier["plan"]["proposal"]==e["shadow"] and e["chosen_pair"]==later["plan"]["pair"]
             and e["chosen"]==later["plan"]["proposal"] and e["chosen_pair"]!=e["shadow_pair"],
             "unearned change of question")
        effects.append({**e,"negative_row":earlier["row"],"instead_row":later["row"],
                        "negative_used_online":earlier["row"] in active,
                        "eligible":earlier["changed"] and later["changed"]})
    return effects

def assess(p,old,docs,audits):
    for m,v in docs.items():
        need(v["latest"]==audits[m]["final"] and v["arm"]==m and
             v["state"]["online_theory"]["teids"]==old["online_theory"]["teids"],"unmatched histories")
    histories={m:historical_first(v["state"]) for m,v in docs.items()}
    active={m:used(old,v,audits[m]) for m,v in docs.items()}
    online={x["row"] for x in active["I"]};tests=audits["I"]["selection"]
    decisions=impacts(tests,online)
    availability={m:exposure(old,v,audits[m]) for m,v in docs.items() if m!="I"}
    other={};switch=Counter()
    actual=docs["I"]["state"];first,timeline=histories["I"]
    qmap=audits["I"]["query_ground"];ids=old["online_theory"]["teids"]
    period0=p["boundary"];end=p["periods"]
    def alternative(m,x,y):
        names,rows=availability[m]
        key=tuple(names.get(blob(actual["id_key"][j])) for j in (x,y))
        if key not in rows:return None
        period,row,result=rows[key]
        return {"period":period,"row":row,"success":result is not None}
    for u in tests["execution"]:
        v=u["plan"];k=v["proposal"];a,b,r=u["application"]
        other[str(u["row"])]={}
        for m in availability:
            item=alternative(m,a,b);prior=histories[m][0].get(k)
            other[str(u["row"])][m]={"input":item,"proposal_first":prior}
            switch["observed_by_"+m]+=int(item is not None)
            switch["observed_by_"+m+"_no_later"]+=int(item is not None and item["period"]<=u["period"])
    per_row=[];census=Counter();facts={}
    for u in tests["execution"]:
        q=u["plan"];k=q["proposal"];s=u["period"];row=u["row"]
        census["test_"+u["status"]]+=1
        census["changed_sampling"]+=int(u["changed"])
        census["probe_supported_by_active_rewrite"]+=int(row in online)
        if u["status"]!="AGREEMENT" or not u["changed"]:continue
        if k not in first:continue
        tick,ordinal=first[k]
        need(s<=tick,"a known certificate was proposed as pending")
        event=actual["joint_review"]["pages"][tick//4-1]["receipts"][ordinal]
        census["agreed_then_same_literal_birth"]+=1
        roles=event["typed"].get("threshold_roles",[])
        if (event["lane"]!="extract" or not roles or event["source"]!=q["source"]
                or len(roles)!=event["typed"]["support"]):continue
        evidence=[(int(t),ref[str(row)]) for t,ref in qmap.items() if str(row) in ref and
                  ref[str(row)]["first"] and int(t)<=tick]
        for observed,link in sorted(evidence):
            slots=[i for i,(_,gs) in enumerate(roles) if link["key"] in gs]
            if not slots or link["count"]!=1:continue
            need(s<=observed and event["child"]==k and q["threshold"]<=len(roles),"evidence timing")
            exact=link["key"] in (kpair(q["ground"]),kpair(q["ground"][::-1]))
            marginal=len(roles)-len(slots)<q["threshold"]
            per_row.append({"law":k,"test":s,"row":row,"period":tick,"ordinal":ordinal,
                  "origin_period":observed,"gk":link["key"],"exact_syntax":exact,"support":len(roles),
                  "threshold":q["threshold"],"slots":slots,"marginal":marginal,
                  "executed_with_online_rule":row in online})
            facts.setdefault(k,{"period":tick,"ordinal":ordinal,"law":k,"receipt":event,"rows":[]})
            facts[k]["rows"].append(per_row[-1])
    for k,e in facts.items():
        t=e["period"];i=e["ordinal"];rows=e["rows"]
        scopes=sorted(set(j for x in rows for j in x["slots"]))
        e["group_marginal"]=rows[0]["support"]-len(scopes)<rows[0]["threshold"]
        e["single_marginal"]=any(x["marginal"] for x in rows)
        e["marginal_exact"]=any(x["marginal"] and x["exact_syntax"] for x in rows)
        e["alternate_birth"]={m:histories[m][0].get(k) for m in availability}
        e["controls_missing_to_tick"]=all(x is None or x[0]>t for x in e["alternate_birth"].values())
        e["controls_missing_to_end"]=all(x is None for x in e["alternate_birth"].values())
        e["held_until"]=[pg["period"] for pg in actual["joint_review"]["pages"]
                         if t<=pg["period"] and any(k in z for z in pg["held"])]
        e["terminal_held"]=end in e["held_until"]
        later=[(n,j,r) for n,j,r in timeline if (n,j)>(t,i)]
        repeat=next(((n,j) for n,j,r in later if r["child"]==k),(end+4,0))
        e["next_registration"]=repeat if repeat[0]<=end else None
        e["ordered_use"]=[{"period":n,"ordinal":j,"receipt":r} for n,j,r in later if n>t
                         and k in r["parents"] and r["child"]!=k and first[r["child"]]==(n,j) and (n,j)<repeat]
        e["online_use"]=[z for z in active["I"] if t<z["period"]<=repeat[0] and k in z["rules"] and
                         all(a in e["held_until"] for a in range(t,z["period"],4))]
        e["later_use"]=bool(e["ordered_use"] or e["online_use"])
    a=[v for v in facts.values() if v["single_marginal"]]
    b=[v for v in a if v["later_use"]]
    sizes={m:Counter(r["status"]for pg in docs[m]["state"]["inquiry"]["pages"]for r in pg["trials"]) for m in ("I","B")}
    equal=all(len(x["plans"])==len(y["plans"])==len(x["trials"])==len(y["trials"])
           and all(r["status"] not in ("PREEMPTED","INCOMPLETE")for r in x["trials"]+y["trials"])
           for x,y in zip(docs["I"]["state"]["inquiry"]["pages"],docs["B"]["state"]["inquiry"]["pages"],strict=True))
    votes={"H1":any(e["eligible"]for e in decisions),"H2":bool(a),"H3":bool(b),
           "H2_group":any(x["group_marginal"] for x in facts.values()),
           "H2_exact":any(x["marginal_exact"]for x in a),
           "H2_both_missing_at_tick":any(x["controls_missing_to_tick"]for x in a),
           "H2_both_missing_at_end":any(x["controls_missing_to_end"]for x in a),
           "H3_both_missing_at_end":any(x["controls_missing_to_end"]for x in b),
           "all_exploration_attempts_matched":equal}
    return {"votes":votes,"trials":{k:dict(v)for k,v in sizes.items()},"counts":dict(census),
            "effects":decisions,"approach":tests,"blind":audits["B"]["selection"],"alternate":other,
            "alternate_counts":dict(switch),"linked_roles":per_row,"formations":list(facts.values()),
            "feedback_counts":{m:len(v) for m,v in active.items()},"feedback_digests":{m:digest(v)for m,v in active.items()}}
