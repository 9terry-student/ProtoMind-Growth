"""Exact application-witness tables. No missing native execution is reconstructed as evidence."""
from bisect import bisect_right
from functools import lru_cache

from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,need


class SemanticMismatch(ValueError):
    pass


class Ledger:
    def __init__(self,snapshots,periods):
        self.periods=tuple(periods)
        self.core=snapshots[periods[-1]]
        self.rows=tuple(map(tuple,self.core["app_cache"]))
        self.cuts={}
        self.pairs={}
        self.tools=tuple(self.core["online_theory"]["teids"])
        for p in periods:
            cp=snapshots[p]
            old=tuple(map(tuple,cp["app_cache"]))
            need(old==self.rows[:len(old)],"application receipts are not an exact chronological prefix")
            n=len(cp["id_key"]); m=len(cp["online_theory"]["teids"])
            need(cp["id_key"]==self.core["id_key"][:n] and cp["id_pair"]==self.core["id_pair"][:n]
                 and tuple(cp["online_theory"]["teids"])==self.tools[:m],
                 "the checkpoint vocabulary was renumbered or its meaning changed")
            self.cuts[p]=len(old)
        self.offsets=tuple(self.cuts[p] for p in periods)
        need(tuple(sorted(self.offsets))==self.offsets,"reversed verified receipt chronology")
        for i,(f,a,x) in enumerate(self.rows):
            need((f,a) not in self.pairs and 0<=f<len(self.core["id_key"]) and 0<=a<len(self.core["id_key"])
                 and (x is None or 0<=x<len(self.core["id_key"])),"invalid or duplicate raw application receipt")
            self.pairs[f,a]=i,x

    @lru_cache(maxsize=16)
    def right_arguments(self,start,end):
        arrival={}
        for i in range(start,end):
            f,a,r=self.rows[i]
            if r is not None:
                arrival.setdefault(a,i)
        return arrival

    def review_of(self,ordinal):
        return self.periods[bisect_right(self.offsets,ordinal)]

    def eval(self,t,a):
        if type(t) is int:
            return self.tools[t],-1,-1
        if t[0]=="V":
            return a,-1,-1
        l=self.eval(t[0],a)
        r=self.eval(t[1],a)
        if l is None or r is None:
            return None
        hit=self.pairs.get((l[0],r[0]))
        if hit is None or hit[1] is None:
            return None
        return hit[1],max(l[1],r[1],hit[0]),hit[0]

    def closed_syntax(self,t,arg):
        if type(t) is int:
            return self.tools[t]
        if t[0]=="V":
            return arg
        return tuple(self.closed_syntax(q,arg) for q in t)

    def pair(self,types,arg):
        a,b=map(lambda t:self.eval(t,arg),types)
        if (a is None or b is None or a[0]!=b[0] or a[2]==b[2]
                or self.closed_syntax(types[0],arg)==self.closed_syntax(types[1],arg)):
            return None
        return {"argument":arg,"value":a[0],"first_joint_ordinal":max(a[1],b[1]),
                "root_receipts":[a[2],b[2]]}


def unary(key):
    e=tuple(map(V.T,equation(key)))
    if e[0]!=e[1] and all(V.is_app(t) for t in e) and len(V.tvars(e[0])|V.tvars(e[1]))==1:
        return e
    return None


def truth_witness(ledger,formula,sample):
    """Reconstruct selected application trees from raw exact rows, then check each semantic result."""
    rows=ledger.rows; tools=ledger.tools
    a=sample["argument"]
    need(0<=a<len(ledger.core["id_key"]),"invalid ground argument")
    extra=set()
    def build(t):
        if type(t) is int:
            return tools[t],["tool",tools[t]],-1
        if t[0]=="V":
            return a,["argument",a],-1
        ll,tt,ix=build(t[0]); rr,uu,jx=build(t[1])
        n,value=ledger.pairs[ll,rr]
        need(value is not None and rows[n]==(ll,rr,value),"exact ground application was not recorded as successful")
        extra.add(n)
        return value,["apply",n,ll,rr,value,tt,uu],max(ix,jx,n)
    left,right=map(build,formula)
    roots=[left[1][1],right[1][1]]
    need(roots==sample["root_receipts"] and len(set(roots))==2 and left[0]==right[0]==sample["value"]
         and max(left[2],right[2])==sample["first_joint_ordinal"],
         "closed receipt tree or result not equal to the registered witness")
    ids=sorted({a}|{x for r in extra for x in rows[r]})
    values=dict(zip(ids,L.tool_terms(ledger.core,ids),strict=True))
    for n in sorted(extra):
        f,b,x=rows[n]
        if L.norm(("A",values[f],values[b]))!=values[x]:
            raise SemanticMismatch("native application receipt %s disagreed under independent primitive semantics" % n)
    return {**sample,"left":left[1],"right":right[1],"independent_closed_result_digest":digest(values[left[0]])}
