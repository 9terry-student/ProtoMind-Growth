"""The blind part. It accepts literal equation keys, the alphabet size and a numeric limit only."""
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc088.retrospective.grounding import fixed


def compact(t):
    if t is None:return None
    if t[0]=="B":return str(t[1])+"."
    if t[0]=="L":return "l"+compact(t[1])
    need(t[0]=="A","open answer")
    return "a"+compact(t[1])+compact(t[2])


def reduce(t,limit):
    try:return Referee(limit).full(t)
    except (Censored,RecursionError):return None


def decode(keys,n,limit):
    # All syntax decisions are settled before the first normalization. There is
    # never a second chance after seeing the denotation of a chosen route.
    steps,counts=fixed(keys,n);table={};warrants=[];levels={}
    def prove(target):
        if target in table:return table[target]
        wave,vs,body,k,d=steps[target];used=set();slots={x:("B",j) for j,x in enumerate(reversed(vs))}
        def expand(t,force=False):
            if not force and t in steps and steps[t][0]<wave:
                used.add(t)
                return prove(t)
            if V.is_var(t):return slots[t[1]]
            need(V.is_app(t),"unjustified leaf")
            u,v=map(expand,t)
            return ("A",u,v) if u is not None and v is not None else None
        q=expand(body,k=="COMPOSE")
        v=None
        if q is not None:
            for _ in vs:q=("L",q)
            v=reduce(q,limit)
        table[target]=v
        warrants.append([V.fmt(target),wave,k,d,vs,sorted(map(V.fmt,used)),compact(v)])
        return v
    values={}
    for name in range(n):
        if name in steps:
            val=prove(name)
            if val is not None:values[name]=val;levels[name]=steps[name][0]
    direct=[i for i in values if levels[i]==1]
    warrants.sort(key=lambda q:(q[1],q[0]))
    record={"alphabet":n,"input_keys":len(keys),"input_digest":digest(sorted(keys)),"shape":counts,
            "resolved":[[i,levels[i],compact(v)] for i,v in values.items()],"direct":direct,
            "unresolved":[i for i in range(n) if i not in values],"warrants":warrants,
            "normalization_or_inherited_censors":sum(q[-1] is None for q in warrants)}
    return values,record
