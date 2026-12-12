"""Reconstruct every opportunity from the actual suffix, then recompute both votes."""
from collections import Counter
from fkc047.observe import digest
from fkc053.verify import need


def census(r,t,ld):
    roots={(a,b):i for i,(a,b,x,e) in enumerate(r["matrix"]["forecasts"])}
    got=[]
    for pair,i in roots.items():
        if pair not in ld.pairs:continue
        j,y=ld.pairs[pair];need(j>=t["prefix"],"earlier receipt used")
        got.append((j,i,[*pair,y]))
    need(sorted(got)==[(x["row"],x["forecast"],x["receipt"]) for x in t["observed"]],"missing or spurious observation")
    return True


def score(r,t):
    m=r["matrix"];d=r["decoder"];o=r["online_decoder"];n=d["alphabet"]
    need(r["seal"]==t["earlier_seal"]==digest([d,o,m]) and n==o["alphabet"]==len(r["tool_eids"]) and
         t["prefix"]==m["rows"] and t["total"]-t["prefix"]==len(t["observed"])+t["nonforecasts"] and
         0<t["earlier_meanings"]<=t["earlier_ids"],"invalid table or horizon")
    c=Counter();c["names"]=n
    for tag,origin in [("active",d),("online",o)]:
        data=t[tag];good=set(data["checked"]);direct=set(data["verified_direct"])
        need([i for i,state in data["names"] if state=="VERIFIED"]==sorted(good)==data["checked"]
            and [i for i,state in data["names"]]==sorted(set(range(n))-set(origin["shape"]["missing"]))
            and direct==good&set(origin["direct"]) and len(data["verified_direct"])==len(direct),"invalid dictionary")
        c[tag+"_names"]=len(good);c[tag+"_direct"]=len(direct);c[tag+"_indirect"]=len(good-direct)
        c[tag+"_not_identified"]=n-len(good);c[tag+"_mismatches"]=data["warrant_counts"].get("MISMATCH",0)
    h1=(4*c["active_names"]>=3*n and 2*c["active_indirect"]>=n and not c["active_mismatches"])
    c["predictions"]=m["root_count"];c["prediction_censors"]=m["unresolved"]
    c["outside_direct_table"]=m["outside_direct"];c["untried_single_pairs"]=m["single_pairs_untried"]
    c["trials"]=len(t["observed"]);c["other_roots"]=t["nonforecasts"]
    lookup={eid:[i] for i,eid in enumerate(r["tool_eids"]) if i not in d["unresolved"]}
    lookup.update({eid:[i,j] for eid,_,i,j in m["double"]})
    order=t["prefix"]-1;hit=[];distinct=set();old=set();answers=set();obs=set()
    for z in t["observed"]:
        ix=z["forecast"];a,b,code,other=m["forecasts"][ix];f,g,v=z["receipt"];j=z["row"]
        need(order<j<t["total"] and ix not in obs and (a,b)==(f,g) and other==z["outside_direct"] and
             z["inputs"]==lookup[a]+lookup[b] and len(z["inputs"])==3 and
             z["new_id"]==(v is not None and v>=t["earlier_ids"]),"altered ordered pair or novelty")
        obs.add(ix);order=j;c["outside_direct_trials"]+=int(other)
        ans=z["answer"]
        if v is None:status="NATIVE_EMPTY"
        elif code is None:status="UNRESOLVED_FORECAST"
        elif not set(z["inputs"])<=set(t["active"]["checked"]):status="UNSUPPORTED_INPUT"
        elif ans is None:status="UNRESOLVED_AUDIT"
        else:
            need(type(z["old_meaning"]) is bool and (z["new_id"] or z["old_meaning"]),"unseen output with prior entity")
            status="CHECKED" if code==ans else "MISMATCH";distinct.add(ans)
            if z["old_meaning"]:old.add(ans)
        need(status==z["status"] and (status in ("CHECKED","MISMATCH"))==(ans is not None),"changed answer")
        c["status_"+status]+=1
        if status!="CHECKED":continue
        fresh=z["new_id"] and not z["old_meaning"]
        c["confirmed_new"]+=int(fresh);c["confirmed_prior"]+=int(not fresh);c["checked_outside_direct"]+=int(other)
        if not (fresh and other):continue
        hit.append(j);answers.add(ans)
        c["first_output_hit"]+=int(z["first_result"]);c["creation_pair_hit"]+=int(z["formation_pair"])
    need(len(distinct)==t["distinct_checked_answers"] and len(old)==t["distinct_checked_old"],"incorrect cardinality")
    c["new_beyond_direct"]=len(hit);c["distinct_new_beyond_direct"]=len(answers)
    h2=bool(hit and not c["status_MISMATCH"] and not c["active_mismatches"])
    return {"H1":h1,"H2":h2,"hits":hit,"counts":dict(c)}
