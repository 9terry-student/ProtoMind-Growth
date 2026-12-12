"""Planning only: can a represented open behavior be distinguished on native tools?
Use pre-existing P260 pilot discoveries only. No P300 or P304 observations.
"""
from collections import Counter
from functools import lru_cache
from itertools import chain
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc058.run import write
from fkc075.retrospective.lazy_sk import Machine,Bound
from fkc076 import index
from fkc076.source import ROOT,PREVIOUS,operational
from fkc076.run import plan_for
from .bounded_beta import Referee,Censored,controls


def diagonal(t):
    if type(t) is int:return t
    if V.is_var(t):return ("V",0)
    return tuple(map(diagonal,t))


def profile(p,case):
    s=case["seed"];need(p["cohort"]=="pilot" and s in p["seeds"] and p["boundary"]==260,"old pilots only")
    cp,h=operational(p,s);world=cp["final_checkpoint"];ids=tuple(world["online_theory"]["teids"])+(0,1)
    m=Machine(world,ids);values=L.tool_terms(world,ids);x=("V",0)
    bank={};lost=[];seen=set()
    @lru_cache(maxsize=None)
    def norm(t):
        try:
            v=m.normal(t,budget=25000);r=Referee(100000).run(L.lower(t,values));need(v==r,"symbolic disagreement")
            return r
        except (Bound,Censored):lost.append(V.J(t));return None
    def insert(t):
        if not V.tvars(t) or t in seen:return
        seen.add(t);u=diagonal(t);key=norm(u)
        if key is not None:bank.setdefault(key,u)
        if V.is_app(t):
            insert(t[0]);insert(t[1])
    insert(x)
    for i in range(len(ids)):insert((i,x));insert((x,i))
    history=index.read(p,s)
    for k,first in history["proofs"].items():
        if first[0]<260:
            for t in V.parse_key(k):insert(t)
    def live(v):
        if v[0] in ("F","B"):return v[0]=="F"
        return any(live(r) for r in v[1:])
    live_terms=[v for v in bank if live(v)];uses=Counter()
    @lru_cache(maxsize=20000)
    def output(v,i):
        t=bank[v]
        try:
            ans=m.normal(t,{0:ids[i]},budget=3000)
            check=Referee(20000).run(v,values[i]);need(ans==check,"ground input check mismatch")
            uses["verified"]+=1;return ans
        except (Bound,Censored):
            uses["censored"]+=1;return None
    answers=[]
    order=sorted(range(len(ids)-2),key=lambda i:(len(str(values[i])),i))
    for z in case["first_three"]:
        key=z["key"];u=diagonal(V.parse_key(key)[0]);value=norm(u)
        if value in bank:
            answers.append({"key":key,"old_diagonal":V.J(bank[value])});continue
        if value is None:
            answers.append({"key":key,"status":"CENSORED"});continue
        bank[value]=u;rest=set(live_terms);used=[];outputs=set()
        for i in order:
            v=output(value,i)
            if v is None:continue
            outputs.add(v);remove=[]
            for b in rest:
                a=output(b,i)
                if a is not None and a!=v:remove.append(b)
            rest.difference_update(remove)
            used.append([i,len(remove)])
            if len(outputs)>=2 and not rest:break
        del bank[value]
        answers.append({"key":key,"distinct_on":used,"distinct_results":len(outputs),"unseparated":len(rest),
                        "one_survivor":V.J(bank[next(iter(rest))]) if rest else None})
    return {"seed":s,"checkpoint":h,"earlier_diagonal_count":len(bank),"earlier_live":len(live_terms),
            "unresolved_terms":lost,"ground_comparisons":dict(uses),"examples":answers}


if __name__=="__main__":
    x=json.loads((PREVIOUS.parent/"retrospective"/"pilot_semantics.json").read_bytes());p=plan_for("pilot")
    result={"status":"HISTORICAL_PILOT_PLANNING_ONLY","controls":controls(),"lineages":[]}
    for c in x["lineages"]:
        a=profile(p,c);result["lineages"].append(a)
        print(c["seed"],a["earlier_live"],len(a["unresolved_terms"]),a["examples"],a["ground_comparisons"],flush=True)
    write(ROOT/"retrospective"/"pilot_operations.json",result)
