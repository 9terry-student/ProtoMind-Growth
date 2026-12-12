"""Unveil hidden implementations only while auditing the already sealed forecasts."""
from collections import Counter
from functools import lru_cache
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc070.bank import closed_values
from fkc075.retrospective.lazy_sk import Machine,Bound
from fkc076.retrospective.bounded_beta import Referee,Censored
from .cross import proof,matching,spelling


def meaning(key):
    """Translate stored binder levels to indices. No earlier acquisition is replayed."""
    def walk(t,d):
        if type(t) is int:
            need(0<=t<d,"invalid canonical level")
            return "B",d-1-t
        if len(t)==2:return "A",walk(t[0],d),walk(t[1],d)
        need(len(t)==3 and t[0]=="L" and type(t[1]) is int and t[1]>0,"not a closed canonical expression")
        z=walk(t[2],d+t[1])
        for _ in range(t[1]):z=("L",z)
        return z
    n,body=key;q=walk(body,n)
    for _ in range(n):q=("L",q)
    return L.norm(q)


def evaluate(p,r,before,after,ld):
    start=ld.cuts[p["boundary"]];rows=ld.rows
    names=r["tool_eids"];n=len(names);m=r["matrix"];d=r["decoder"];o=r["online_decoder"]
    v,proofs=proof(set(r["active_red"]+r["balanced"]),n,d)
    online,extra=proof(set(r["online"]),n,o)
    # The independent table enumeration uses only the prefix.
    earlier=rows[:start];vals=matching(names,earlier,v,d["direct"],m)
    hidden=L.tool_terms(before,names);local=Machine(before,names)
    left,right=p["symbolic_limits"]
    @lru_cache(None)
    def term(t):
        try:
            y=local.normal(t,budget=left)
            z=Referee(right).full(L.lower(t,hidden))
        except (Censored,Bound,RecursionError):return None
        need(y==z,"unblinding disagreement");return y
    def corroborate(named,assign,record):
        cases=[];support={};c=Counter()
        for target,wave,k,side,slots,uses,code in record["warrants"]:
            t=V.parse_key(target+"==0")[0]
            if code is None:status="NO_PREDICTION"
            elif any(support[u]!="VERIFIED" for u in uses):status="MISSING_SUPPORT"
            else:
                checked=term(t)
                if k!="COMPOSE":
                    pair=V.parse_key(k);a,b=map(term,pair)
                    if a is None or b is None:checked=None
                    else:need(a==b,"prior source not true")
                if checked is None:status="UNRESOLVED"
                else:status="VERIFIED" if checked==assign[t] else "MISMATCH"
            support[target]=status;c[status]+=1
            if type(t) is int:cases.append([t,status])
        good=sorted(i for i,status in cases if status=="VERIFIED")
        need(all(named[i]==hidden[i] for i in good),"incorrect blind identification")
        return {"names":sorted(cases),"checked":good,"verified_direct":sorted(set(good)&set(record["direct"])),
                "warrant_counts":dict(c),"confirmation_digest":digest(support)}
    primary=corroborate(v,proofs,d);comparison=corroborate(online,extra,o)
    # Compare against ALL earlier recorded values, not just named outputs.
    boundary=len(before["id_key"]);old={spelling(meaning(k)) for k in before["id_key"]}
    raw=Machine(after,range(len(after["id_key"])));closed=closed_values(after)
    @lru_cache(None)
    def value(i):
        a=raw.normal(i,budget=left)
        b=closed(i);k=meaning(after["id_key"][i])
        need(k==a==b,"different actual result from independent DAG and key")
        return a
    table={(a,b):(j,code,ind) for j,(a,b,code,ind) in enumerate(m["forecasts"])}
    code_to_id={};exposures=[];seen_outputs=set();old_match=set();others=0
    lookup={d:[x,y] for d,_,x,y in m["double"]}
    for i in v:lookup[names[i]]=[i]
    for j in range(start,len(rows)):
        a,b,w=rows[j]
        first=w is not None and w not in seen_outputs
        if w is not None:seen_outputs.add(w)
        if (a,b) not in table:others+=1;continue
        ordinal,forecast,ind=table[a,b]
        record={"row":j,"forecast":ordinal,"receipt":[a,b,w],"outside_direct":ind,"first_result":first,
                "formation_pair":w is not None and list(after["id_pair"][w] or [])==[a,b],
                "inputs":lookup[a]+lookup[b],"answer":None,"status":None,"new_id":w is not None and w>=boundary,
                "old_meaning":None}
        if w is None:record["status"]="NATIVE_EMPTY"
        elif forecast is None:record["status"]="UNRESOLVED_FORECAST"
        elif not set(record["inputs"])<=set(primary["checked"]):record["status"]="UNSUPPORTED_INPUT"
        else:
            try:
                f,g,x=map(value,(a,b,w))
                actual=Referee(right).full(("A",f,g))
                need(x==actual==L.norm(("A",f,g)),"incorrect new receipt")
                need(f==L.norm(vals[a]) and g==L.norm(vals[b]),"incorrect earlier compound")
                ans=spelling(x);record.update(answer=ans,old_meaning=ans in old,
                         status="CHECKED" if ans==forecast else "MISMATCH")
                if ans in old:old_match.add(ans)
                code_to_id.setdefault(ans,[]).append(j)
            except (Bound,Censored,RecursionError):record["status"]="UNRESOLVED_AUDIT"
        exposures.append(record)
    return {"active":primary,"online":comparison,"earlier_ids":boundary,"earlier_meanings":len(old),
            "existing_key_digest":digest(sorted(old)),"prefix":start,"total":len(rows),
            "nonforecasts":others,"observed":exposures,"distinct_checked_answers":len(code_to_id),
            "distinct_checked_old":len(old_match),"earlier_seal":r["seal"]}
