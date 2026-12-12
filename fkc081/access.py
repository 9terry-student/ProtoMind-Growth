"""Detached proofs of access, separate from proof histories and the learner's actual decisions."""
from functools import lru_cache
from collections import Counter
from fkc045 import verify as V
from fkc053.verify import need,raw
from fkc053 import lambda_check as L
from fkc075.retrospective.lazy_sk import Bound
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc077.space import only_named
from fkc080.schema import instance
from protomind_core import core as C


def visit(t,path=()):
    yield path,t
    if V.is_app(t):
        for j in range(2):yield from visit(t[j],path+(j,))


def put(t,path,y):
    if not path:return y
    if path[0]==0:return (put(t[0],path[1:],y),t[1])
    return (t[0],put(t[1],path[1:],y))


def orientations(keys,reverse=False):
    for k in keys:
        a,b=V.parse_key(k)
        for direction,u,v in [(0,a,b),(1,b,a)] if reverse else [(0,a,b)]:
            if u!=v and V.tvars(v)<=V.tvars(u):yield k,direction,u,v


class System:
    def __init__(self,keys,reverse=False):
        self.rules=list(orientations(keys,reverse))
        self.pairs=[(u,v) for k,o,u,v in self.rules]
        self.ref=V.NF(self.pairs,1)
        self.roots=lru_cache(maxsize=25000)(self.at_root)
        if not reverse:
            need(len(keys)==len(self.rules),"invalid directed occurrence")
            self.native=[(V.J(u),V.J(v)) for u,v in self.pairs];self.idx=C.build_rule_index(self.native)

    def at_root(self,t):
        rows=[]
        for i in self.ref.cands(t):
            k,f,a,b=self.rules[i];env=instance(a,t)
            if env is not None:rows.append((k,f,V.subst(b,env)))
        return tuple(rows)

    def moves(self,t):
        for path,sub in visit(t):
            for k,f,value in self.roots(sub):yield k,f,path,put(t,path,value)

    def step(self,t):
        value,trail=C.rewrite_with_trace(V.J(t),self.native,max_steps=1,rule_index=self.idx)
        answer=self.ref.step(t)
        if answer is None:
            need(not trail and V.T(value)==t,"phantom first step")
            return None
        u,i,pos=answer
        need(len(trail)==1 and trail[0]["law_idx"]==i and tuple(trail[0]["path"])==pos and u==V.T(value),"priority mismatch")
        return {"key":self.rules[i][0],"position":list(pos),"result":V.J(u)}


def exact(step,k,v):
    return step is not None and step["key"]==k and step["position"]==[] and V.T(step["result"])==v


def date(record,k):return record["origins"][k][0]


def all_assign(t,x):return V.subst(t,{i:x for i in V.tvars(t)})


class Assay:
    def __init__(self,record,after,algebra):
        self.r=record;self.alg=algebra;self.stats=Counter()
        self.old=System(record["online"]);self.bal=System(record["balanced"],True)
        self.present=System(list(map(raw,after["online_law_snapshot"]["laws"])))
        self.form=lru_cache(maxsize=50000)(self.nf)
        self.valid=lru_cache(maxsize=12000)(self.proof)

    def nf(self,t):
        a=self.alg
        try:
            n=a.m.normal(t,budget=a.sl);other=Referee(a.sr).full(L.lower(t,a.values))
            need(n==other,"normal form mismatch with free labels preserved")
            self.stats["dual_symbolic_forms"]+=1
            return n
        except (Bound,Censored,RecursionError):
            self.stats["unknown_forms"]+=1
            return None

    def proof(self,k):
        u,v=V.parse_key(k);x,y=self.form(u),self.form(v)
        if x is None or y is None:return False
        need(x==y,"invalid proof")
        return True

    def closed(self,k,a,b):
        out=[]
        for i in self.r["input_order"]:
            u,v=all_assign(a,i),all_assign(b,i)
            prior=self.old.step(u);present=self.present.step(u)
            yes=prior is None and u!=v and exact(present,k,v)
            out.append({"input":i,"before":prior,"after":present,"success":yes})
            if yes:break
        return out

    def case(self,k):
        a,b=V.parse_key(k);n=len(self.r["tool_eids"])
        need(a!=b and V.tvars(b)<=V.tvars(a),"not ordered")
        z={"key":k,"old_vocabulary":only_named(a,n) and only_named(b,n),"open":bool(V.tvars(a)),
           "projection":V.is_var(b),"status":"OUTSIDE","supports":[],"trials":[]}
        if not z["old_vocabulary"] or not z["open"]:return z
        prior=self.old.step(a);current=self.present.step(a)
        z.update(before=prior,after=current,self_selected=exact(current,k,b))
        if prior:
            z["status"]="OLD_STEP";return z
        targets={};direct=[];steps=0
        for bk,flip,path,t in self.bal.moves(a):
            steps+=1
            if t==b:
                direct.append([bk,flip,path]);continue
            if t==a:continue
            if t not in targets:targets[t]=[(rk,v) for rk,_,v,u in self.old.moves(t) if u==b]
            for rk,pos in targets[t]:
                if bk==rk:continue
                ok=all(self.valid(y) for y in [k,bk,rk])
                z["supports"].append({"bridge":bk,"direction":flip,"site":list(path),"intermediate":V.J(t),"reducer":rk,
                                      "second_site":list(pos),"later_bridge":date(self.r,bk)>date(self.r,rk),"verified":ok})
        z.update(balanced_matches=steps,direct_balance=direct)
        if direct:z["status"]="DIRECT_BALANCE"
        elif not z["supports"]:z["status"]="NO_TWO_STEP"
        elif not any(h["verified"] for h in z["supports"]):z["status"]="CENSORED"
        elif not any(h["later_bridge"] and h["verified"] for h in z["supports"]):z["status"]="OTHER_CHRONOLOGY"
        else:z["status"]="YOUNGER_BRIDGE"
        if z["supports"] and z["self_selected"]:z["trials"]=self.closed(k,a,b)
        return z
