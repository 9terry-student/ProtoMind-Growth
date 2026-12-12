"""Exploratory structure inventory at FKC-077 *entry* (P264 or P304), not a mature verdict."""
from collections import Counter
from functools import lru_cache
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077 import index
from fkc077.assay import active
from fkc077.source import ROOT,operational
from fkc077.space import Algebra,X


def enter(t,x):
    if type(t) is int:return t
    if V.is_var(t):return x
    return enter(t[0],x),enter(t[1],x)


def path(t):
    """Steps from the unique argument to the root; reject two open branches."""
    if type(t) is int:return None
    if V.is_var(t):return [] if t==X else None
    a,b=t
    if not V.tvars(a):
        z=path(b)
        if z is not None:return z+[(a,X)]
    elif not V.tvars(b):
        z=path(a)
        if z is not None:return z+[(X,b)]
    return None


def compose(steps):
    t=X
    for r in steps:t=enter(r,t)
    return t


def splits(k):
    if not (k.endswith("==v0") or k.startswith("v0==")):return
    a,b=V.parse_key(k)
    if a==X:a,b=b,a
    z=path(a)
    if not z or b!=X:return
    for i in range(1,len(z)):
        d,e=compose(z[i:]),compose(z[:i])
        need(enter(d,e)==a,"not a literal factorization")
        yield d,e


def reverse(a,d,e):
    de=enter(d,e);ed=enter(e,d)
    u=a.symbol(de);v=a.symbol(ed)
    if u is None or v is None:return "CENSORED",None
    need(u==a.symbol(X),"native split failed open identity")
    if v==u:return "TWO_SIDED",None
    h=a.symbol(enter(ed,ed))
    if h is None:return "CENSORED",None
    need(h==v,"inconsistent reverse projection")
    for i in a.order:
        z=a.probe(ed,i)
        if z is not None and z!=a.values[i]:
            return "PROPER",[i,digest(a.values[i]),digest(z)]
    return "NO_CONCRETE_DIFFERENCE",None


def entry(p,s):
    src,h=operational(p,s);world=src["final_checkpoint"];a=Algebra(p,world,world)
    earlier=index.read(p,s);current=active(world);closed=0;ids=set();active_ids=set();complex_ids=set();cases=[]
    stats=Counter();seen=set();embedded=a.symbol((len(a.ids)-2,X))
    for k,origin in sorted(earlier["proofs"].items()):
        for d,e in splits(k):
            seen.add(k);label,diff=reverse(a,d,e);stats[label]+=1
            if k in current:stats["ACTIVE_"+label]+=1
            if label!="PROPER":continue
            left=a.symbol(d);right=a.symbol(e);need(left is not None and right is not None,"factor bound")
            i=(left,right);ids.add(i)
            if k not in current:continue
            active_ids.add(i)
            if right==embedded:stats["active_K_embedding"]+=1
            else:
                complex_ids.add(i)
                if len(cases)<3:cases.append({"key":k,"origin":origin,"D":V.J(d),"E":V.J(e),"difference":diff})
    return {"seed":s,"period":p["boundary"],"checkpoint_sha256":h,"counts":dict(stats),
            "all_identity_keys_with_cuts":len(seen),"proper_pairs":len(ids),"active_proper_pairs":len(active_ids),
            "active_proper_excluding_K_as_embedding":len(complex_ids),"examples_not_K":cases}


if __name__=="__main__":
    out={"status":"EXPLORATORY_ENTRY_STATES_ONLY","cases":[]}
    for group in ("pilot","confirmatory"):
        p=index.plan(group)
        for s in p["seeds"]:
            z=entry(p,s);out["cases"].append(z)
            print(s,z["counts"],z["proper_pairs"],z["active_proper_pairs"],z["active_proper_excluding_K_as_embedding"],flush=True)
    write(ROOT/"retrospective"/"splits.json",out)
