"""Exact individual schema applications, detached from learning, with independently checked substitutions."""
from collections import Counter
from functools import lru_cache
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need,raw
from fkc075.retrospective.lazy_sk import Bound
from fkc076.retrospective.bounded_beta import Censored,Referee
from fkc077.assay import active
from fkc077.space import Algebra,X
from protomind_core import core as C


def instance(p,t):
    """Top-down term equations and a second, recursive, first-order matcher must agree."""
    stack=[(p,t)];env={};ok=True
    while stack:
        u,v=stack.pop()
        if V.is_var(u):
            if env.setdefault(u[1],v)!=v:ok=False;break
        elif type(u) is int:
            if u!=v:ok=False;break
        elif V.is_app(v):
            stack.extend(zip(u,v))
        else:ok=False;break
    independent={}
    need(ok==V.match(p,t,independent) and (not ok or env==independent and V.subst(p,env)==t),"disagreeing substitutions")
    if ok:return env


def candidates(earlier):
    for k in sorted(earlier):
        if "==v" not in k or "v1" not in k:continue
        u,v=V.parse_key(k);variables=V.tvars(u)
        if V.is_var(v) and len(variables)>=2 and v[1] in variables:
            yield k,u,v


def certify(a,u,v):
    """Keep free names distinct. The unary ground helper would identify them."""
    def independent(t):return Referee(a.sr).full(L.lower(t,a.values))
    try:
        x,y=a.m.normal(u,budget=a.sl),a.m.normal(v,budget=a.sl)
        m,n=independent(u),independent(v)
        need(x==y==m==n==("F",v[1]),"incorrect universal proof")
        return True
    except (Bound,Censored,RecursionError):
        return False


class Archive:
    def __init__(self,p,cp,history):
        self.a=Algebra(p,cp,cp);self.proofs=history["proofs"];self.held=active(cp)
        self.rules=list(candidates(self.proofs));self.active_rules=[r for r in self.rules if r[0] in self.held]
        self.forms={};self.query=lru_cache(maxsize=160000)(self._query)
        self.s=cp["online_law_snapshot"]
        need(self.held<=self.proofs.keys() and self.s["period"]==history["boundary"]==cp["completed_periods"] and
             self.s["tool_eids"]==cp["online_theory"]["teids"],"unbound active book")
        self.order=[raw(r) for r in self.s["laws"]]
        need(len(self.order)==len(set(self.order)) and set(self.order)<=self.held,"foreign or repeated online rule")
        self.positions={k:i for i,k in enumerate(self.order)}
        self.native=[(v["lhs"],v["rhs"]) for v in self.s["laws"]]
        self.index=C.build_rule_index(self.native)
        self.reference=V.NF([V.parse_key(k) for k in self.order],1)
        choices=[];seen=set()
        for i in self.a.order:
            z=self.a.values[i]
            if z not in seen:choices.append(i);seen.add(z)
            if len(choices)==2:break
        need(len(choices)==2,"need two different earlier inputs")
        self.choices=choices

    def _query(self,t,include_past):
        need(V.tvars(t)=={0} and V.is_app(t),"not an open unary case")
        answer=[]
        for k,u,v in (self.rules if include_past else self.active_rules):
            env=instance(u,t)
            if env is None or env[v[1]]!=X:continue
            need(V.subst(v,env)==X and len(env)>=2 and any(not V.is_var(r) for r in env.values()),
                 "vacuous rule occurrence")
            if k not in self.forms:
                self.forms[k]={"origin":self.proofs[k],"active":k in self.held,"online_index":self.positions.get(k),
                               "general_verified":certify(self.a,u,v),"variables":len(env)}
            answer.append([k,{str(a):V.J(b) for a,b in sorted(env.items())}])
        return answer

    def checked(self,t,history=False):
        hits=self.query(t,history)
        return [k for k,env in hits if self.forms[k]["general_verified"]]

    def priority(self,t):
        """One root-priority decision on two detached closed encodings, not a learner episode."""
        hits=[]
        for i in self.choices:
            z=V.subst(t,{0:i})
            ans,tape=C.rewrite_with_trace(V.J(z),self.native,max_steps=1,rule_index=self.index)
            step=self.reference.step(z);entry={"input":i,"exact":ans==i,"rule":None,"path":None}
            if step is None:
                need(tape==[] and V.T(ans)==z,"phantom rewrite")
            else:
                result,r,path=step
                need(len(tape)==1 and result==V.T(ans) and r==tape[0]["law_idx"] and tuple(tape[0]["path"])==path,"step priority mismatch")
                entry.update(rule=self.order[r],path=list(path))
            hits.append(entry)
        return hits

    def information(self):
        return {"historical_schemas":len(self.rules),"active_schemas":len(self.active_rules),"recorded_rules":self.forms,
                "example_indices":self.choices,"stats":dict(self.a.stats)}
