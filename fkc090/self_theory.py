"""Classify self-application equations from recorded literals before consulting interpretations."""
from collections import defaultdict
from itertools import product
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc088.retrospective.grounding import clauses
from fkc089.retrospective.whole import closure

I=("L",("B",0))
T=("L",("L",("A",("B",0),("B",1))))
TT=L.norm(("A",T,T))
KI=L.norm(("A",L.K,I))
KKI=L.norm(("A",L.K,KI))
ALTS=(("I",I),("TT",TT),("K",L.K),("S",L.S),("KI",KI),("KKI",KKI))


def normal(t):
    try:v=Referee(100000).full(t)
    except (Censored,RecursionError):return None
    try:w=L.norm(t)
    except (RecursionError,AssertionError):return None
    need(v==w,"different beta-eta interpretations")
    return v


def roles(prior,n):
    first=defaultdict(list);second=defaultdict(list)
    def count(t,f):
        if V.is_var(t):return 0
        if t==(f,f):return 1
        if type(t) is int:return None
        a,b=count(t[0],f),count(t[1],f)
        return None if a is None or b is None else a+b
    for h,vs,body,k,d in clauses(prior,n)[0]:
        if k=="COMPOSE" or not vs:continue
        item=[prior[k][0],k,d,vs,V.J(body)]
        if V.is_app(h) and type(h[0]) is int and h[0]==h[1] and count(body,None)==0:
            first[h[0]].append(item)
        if type(h) is int and count(body,h):
            second[h].append(item)
    return {f:{"A":sorted(first[f]),"B":sorted(second[f])} for f in sorted(first.keys()|second.keys())}


def choose(group):
    out=[]
    for a,b in product(group["A"],group["B"]):
        if a[1]!=b[1]:out.append([max(a[0],b[0]),min(a[0],b[0]),a,b])
    return min(out)[2:] if out else None


def abstraction(rule,f,p):
    vs=rule[3];arg={v:("B",i) for i,v in enumerate(reversed(vs))}
    def go(t):
        if t==(f,f):return p
        if V.is_var(t):return arg[t[1]]
        need(V.is_app(t),"other name in a selected premise")
        return "A",go(t[0]),go(t[1])
    z=go(V.T(rule[4]))
    for _ in vs:z=("L",z)
    return normal(z)


def solve(f,a,b):
    p=abstraction(a,f,None);r={"f":f,"pair":[a,b],"p":p,"trials":[],"values":None}
    if p is None:return {**r,"status":"UNRESOLVED_SELF"}
    phi=lambda q:abstraction(b,f,q)
    z=phi(p)
    if z is None:return {**r,"status":"UNRESOLVED_ACTION"}
    g=normal(("A",z,z))
    if g is None:return {**r,"status":"UNRESOLVED_FIXED_POINT"}
    need(g==p,"recorded conjunction inconsistent")
    r["unique"]=z
    other=normal(("A",L.K,p))
    if other is None or other==z:return {**r,"status":"NO_A_ONLY"}
    for label,q in ALTS:
        if q==p:continue
        y=phi(q);w=normal(("A",y,y)) if y is not None else None
        flag="UNRESOLVED" if w is None else "FIXED" if w==q else "NOT_FIXED"
        r["trials"].append([label,flag])
        if flag=="FIXED":
            need(len({z,y,other})==3,"invalid distinct models")
            return {**r,"status":"IDENTIFIED","values":[z,other,y],"selected_q":q}
    return {**r,"status":"NO_B_ONLY"}


def assemble(prior,active,on,n):
    groups=roles(prior,n)
    index=[];entries=[]
    for f,group in groups.items():
        need(0<=f<n,"unregistered name")
        row={"name":f,"sets":group}
        for label,domain in [("all",prior),("active",active),("online",on)]:
            row[label]=choose({t:[q for q in seq if q[1] in domain] for t,seq in group.items()})
        if row["all"]:entries.append(solve(f,*row["all"]))
        index.append(row)
    # Descriptive no-opaque-compound control only. Not a selection criterion.
    simple=closure(prior,n,"atoms")
    return {"index":index,"tests":entries,"atomic":sorted(simple),"group_digest":digest(index)}
