"""Fresh equalities can refute specified meanings; they need not follow from the self-pair alone."""
from functools import lru_cache
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc075.retrospective.lazy_sk import Machine,Bound
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc088.sampling import shape,symbols
from fkc088.checks import tokens
from .independent import pure
from .self_theory import ALTS


def free(t):
    if t is None or t[0]=="B":return set()
    if t[0]=="F":return {t[1]}
    if t[0]=="L":return free(t[1])
    return free(t[1])|free(t[2])


def relation(u):
    return "UNKNOWN" if None in u else "TRUE" if u[0]==u[1] else "FALSE"


def judgment(views,margin):
    actual,left,right,rigid=views
    if relation(actual)=="UNKNOWN":return "UNRESOLVED_ACTUAL"
    need(relation(actual)=="TRUE","not a true reported equality")
    if not free(actual[0]):return "CONSTANT"
    if "UNKNOWN" in (relation(left),relation(right)):return "UNRESOLVED_MODELS"
    if not all(relation(q)=="FALSE" for q in (left,right)):return "ALTERNATIVE_SURVIVES"
    if relation(rigid)=="UNKNOWN":return "SPLIT_UNRESOLVED_RIGID"
    if relation(rigid)=="FALSE":return "SPLIT_DEPENDS_ON_OTHERS"
    if not any(i>=margin for i in free(rigid[0])):return "SPLIT_NO_LIVE_OTHER"
    return "SPLIT_UNIVERSAL"


def fresh_keys(log,prior,p):
    j=str(p["periods"]);cy=log["audit"][j]["cycle"]
    old=prior|set(cy["carried_in_keys"])|set(cy["dormant_in_keys"])
    a={shape(k) for k in old};b={tokens(k) for k in old}
    need(len(a)==len(b),"mismatched prior renaming classes")
    out=[]
    for seq,z in enumerate(log["relations"][j]["events"],1):
        k=z["child"];s=shape(k);t=tokens(k)
        need((s in a)==(t in b),"freshness disagreement")
        if s not in a:out.append([seq,k])
        a.add(s);b.add(t)
    return out


def classify(p,r,before,after,log,prior,events,end):
    ids=r["tool_eids"];n=len(ids)
    truth=L.tool_terms(before,ids)
    machine=Machine(before,ids)
    @lru_cache(maxsize=120000)
    def check(t,f,new,margin):
        def lower(x):
            if type(x) is int:
                if x==f:return new
                return ("F",margin+x) if margin is not None else truth[x]
            if V.is_var(x):return "F",x[1]
            return "A",lower(x[0]),lower(x[1])
        raw=lower(t)
        try:ans=Referee(p["symbolic_limits"][1]).full(raw)
        except (Censored,RecursionError):return None
        independent=[("F",margin+i) for i in range(n)] if margin is not None else list(truth)
        independent[f]=new
        try:second=L.norm(L.lower(t,independent))
        except (AssertionError,RecursionError):return None
        need(second==ans,"distinct interpretations")
        if margin is None and new==truth[f]:
            try:other=machine.normal(t,budget=p["symbolic_limits"][0])
            except (Bound,RecursionError):return None
            need(other==ans,"primitive open result")
        return ans
    candidates={x["f"]:x for x in r["self"]["tests"] if x["status"]=="IDENTIFIED"}
    td=log["audit"][str(p["periods"])]["cycle"];dormant=set(td["dormant_out_keys"])
    have={v[1] for x in candidates.values() for v in x["pair"]}
    direct=[];ordered=[];attempted=0
    for group in events.values():
        for e in group:
            if e["lane"]!="expand":continue
            ordered.append(e["ordinal"])
            for i,a in enumerate(e["parents"]):
                if a in have and i in e["explicit"]:direct.append([e["event"],e["ordinal"],i,a,e["key"]])
    fresh=fresh_keys(log,prior,p);data=[]
    for j,k in fresh:
        sides=V.parse_key(k);syms=symbols(sides)
        if sides[0]==sides[1] or not all(V.tvars(x) for x in sides) or not syms<=set(range(n)):continue
        if not candidates.keys()&syms:continue
        first,=(z for z in events[k] if z["event"]==j)
        bound=1+max(V.tvars(sides[0])|V.tvars(sides[1]))
        for f in sorted(candidates.keys()&syms):
            z,x,y=map(pure,candidates[f]["values"]);need(z==truth[f],"wrong forecast")
            views=[[check(t,f,identity,var) for t in sides] for identity,var in
                   [(z,None),(x,None),(y,None),(z,bound)]]
            row={"event":j,"key":k,"lane":first["lane"],"source":first["source"],"name":f,
                 "other":sorted(syms-{f}),"direct_parent":[v for v in direct if v[0]==j and
                     v[3] in {a[1] for a in candidates[f]["pair"]}],
                 "margin":bound,"views":views,"status":judgment(views,bound),
                 "active":k in end,"dormant":k in dormant}
            row["other_omission"]=None
            if row["status"]=="SPLIT_DEPENDS_ON_OTHERS" and attempted<4:
                attempted+=1;tried=[];witness=None
                for other in row["other"]:
                    for label,v in ALTS:
                        if label not in ("I","K","S"):continue
                        alt=[check(t,other,v,None) for t in sides]
                        verdict=relation(alt);tried.append([other,label,verdict])
                        if verdict=="FALSE":
                            witness=[other,label,alt];break
                    if witness:break
                row["other_omission"]={"tried":tried,"witness":witness}
            data.append(row)
    expect=[[j,f] for j,k in fresh if all(V.tvars(t) for t in V.parse_key(k))
        and V.parse_key(k)[0]!=V.parse_key(k)[1] and symbols(V.parse_key(k))<=set(range(n))
        for f in sorted(candidates) if f in symbols(V.parse_key(k))]
    need(expect==[[x["event"],x["name"]] for x in data],"omitted event")
    return {"preceding":r["seal"],"first_shapes":fresh,"tests":data,"direct":sorted(direct),
            "all_expansions":len(ordered),"terminal_dormant":sorted(dormant)}
