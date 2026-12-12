"""Exploratory calibration. Infer tool meanings using only the syntax of recorded equations."""
from collections import Counter
from fkc045 import verify as V


def clauses(keys,n):
    # Terms are not compared by raw S/K. An application is a constructor only.
    terms=set();rules=[]
    def gather(t):
        if V.is_app(t):gather(t[0]);gather(t[1])
        if not V.tvars(t):terms.add(t)
    for k in sorted(keys):
        pair=V.parse_key(k)
        for direction in (0,1):
            h,body=pair[direction],pair[1-direction];gather(h)
            vs=[]
            while V.is_app(h) and V.is_var(h[1]):
                vs.insert(0,h[1][1]);h=h[0]
            if not V.tvars(h) and len(vs)==len(set(vs)) and V.tvars(body)<=set(vs):
                rules.append([h,vs,body,k,direction])
    for t in sorted(terms,key=lambda t:(V.size(t),V.fmt(t))):
        if V.is_app(t):rules.append([t,[],t,"COMPOSE",None])
    return rules,terms


def fixed(keys,n):
    rules,terms=clauses(keys,n);decoded={};history=[];waves=[]
    def available(t,root=False):
        if t in decoded and not root:return True
        if V.is_var(t):return True
        return V.is_app(t) and available(t[0]) and available(t[1])
    while True:
        new={}
        for t,vs,body,k,d in rules:
            if t in decoded or t in new:continue
            if available(body,k=="COMPOSE"):new[t]=[len(waves)+1,vs,body,k,d]
        if not new:break
        decoded.update(new);history.append(new)
        waves.append([len(new),sum(type(t) is int for t in new)])
    return decoded,{"terms":len(terms),"decoded":len(decoded),"rules":len(rules),"waves":waves,
                    "named":sum(i in decoded for i in range(n)),"missing":[i for i in range(n) if i not in decoded]}

from fkc053 import lambda_check as L
from fkc076.retrospective.bounded_beta import Referee,Censored


def close(keys,n):
    rules,terms=clauses(keys,n);ground={};records={};fails=[]
    def replace(t,env,used,compose=False):
        if not compose and t in ground:
            used.add(t)
            return ground[t]
        if V.is_var(t):return env[t[1]]
        if V.is_app(t):return "A",replace(t[0],env,used),replace(t[1],env,used)
        raise KeyError("unknown")
    count=[]
    while True:
        new={};saturated=len(count)+1
        for t,vs,body,key,d in rules:
            if t in ground or t in new:continue
            used=set()
            try:raw=replace(body,{x:("B",i) for i,x in enumerate(reversed(vs))},used,key=="COMPOSE")
            except KeyError:continue
            for _ in vs:raw=("L",raw)
            try:q=Referee(100000).full(raw)
            except (Censored,RecursionError):
                fails.append([V.fmt(t),key]);continue
            assert q==L.norm(raw)
            new[t]=q;records[t]=(saturated,key,d,vs,sorted(used,key=V.fmt))
        if not new:break
        ground.update(new);count.append(sum(isinstance(t,int) for t in new))
    return {i:ground[i] for i in range(n) if i in ground},records,count,fails
