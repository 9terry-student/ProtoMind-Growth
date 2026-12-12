"""Exploratory all-carried screen in the same two historical pilot reviews.

The inverse graph allows substitutions referring to *any* bank entity, even one that
may not have an expression over current promoted tools. A match is a possible
explanation, not proof that the learner used it. No open application is rewritten.
"""
from collections import defaultdict
from functools import lru_cache
import json,sys
from pathlib import Path
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need,kpair,raw
from fkc058.run import write
from fkc063.ancestry import reviews
from fkc073.ancestry_input import before
from fkc074.bank import historical_plan,checked_frame
from fkc074.source import member,previous,ROOT


class Bound(Exception):
    pass


class NativeQuotient:
    def __init__(self,ids,rows):
        self.ids=ids;self.fwd={};self.rev=defaultdict(list);self.by_x=defaultdict(list);self.by_y=defaultdict(list)
        for i,(x,y,z) in enumerate(rows):
            if z is None:continue
            need((x,y) not in self.fwd,"repeated ground row")
            self.fwd[x,y]=z
            self.rev[z].append((x,y));self.by_x[z,x].append((x,y));self.by_y[z,y].append((x,y))
    def appl(self,x,y):
        if type(x) is int and type(y) is int:return self.fwd.get((x,y),(x,y))
        return (x,y)
    @lru_cache(maxsize=180000)
    def prepare(self,t):
        if type(t) is int:return self.ids[t]
        if V.is_var(t):return t
        return self.appl(self.prepare(t[0]),self.prepare(t[1]))
    def form(self,k):return tuple(self.prepare(x) for x in V.parse_key(k))
    def apply(self,t,m):
        if type(t) is int:return t
        if V.is_var(t):return m[t[1]]
        return self.appl(self.apply(t[0],m),self.apply(t[1],m))
    def possible(self,p,q,m):
        if type(p) is int:return p==q
        if V.is_var(p):return p[1] not in m or m[p[1]]==q
        return not V.is_var(q)
    def solve(self,p,q,m):
        self.cost+=1
        if self.cost>self.cap:raise Bound
        if not self.possible(p,q,m):return
        if type(p) is int:
            yield m;return
        if V.is_var(p):
            if p[1] in m:yield m
            else:yield dict(m)|{p[1]:q}
            return
        if type(q) is int:
            candidates=self.rev.get(q,())
            for side,idx in ((0,self.by_x),(1,self.by_y)):
                u=p[side];v=m.get(u[1]) if V.is_var(u) else u
                if type(v) is int:candidates=idx.get((q,v),());break
        else:candidates=(q,)
        for a,b in candidates:
            self.cost+=1
            if self.cost>self.cap:raise Bound
            if not self.possible(p[0],a,m) or not self.possible(p[1],b,m):continue
            for e in self.solve(p[0],a,m):yield from self.solve(p[1],b,e)
    def match(self,p,q):
        for pair in (q,q[::-1]):
            if not self.possible(p[0],pair[0],{}) or not self.possible(p[1],pair[1],{}):continue
            i=int(type(pair[0]) is int and type(pair[1]) is not int)
            for env in self.solve(p[i],pair[i],{}):
                for m in self.solve(p[1-i],pair[1-i],env):
                    need(tuple(self.apply(t,m) for t in p)==pair,"inverse witness failed joint forward evaluation")
                    return m
        return None


def checks():
    Q=NativeQuotient([0,1,2,3,4],[(0,1,2),(2,3,4),(1,0,4)])
    Q.cost=0;Q.cap=200
    x=("V",0);y=("V",1)
    p=(((0,x),y),x)
    need(Q.match(p,((2,y),1))=={0:1,1:y},"historical pair hidden by a name not recovered")
    need(Q.match(p,(1,(2,y)))=={0:1,1:y},"reverse orientation")
    need(Q.match(p,((2,y),3)) is None,"inconsistent binding admitted")
    need(Q.match(((x,0),(x,y)),(4,(1,y)))=={0:1,1:y},"wrong inverse branch")
    Q.cost=0;Q.cap=0
    try:Q.match(p,((2,y),1))
    except Bound:pass
    else:raise ValueError("capped result should be unknown")


def probe(s,d):
    cases=json.loads((d/f"old-pilot-shadow-{s}.json").read_bytes())
    p=historical_plan("pilot");t=cases["period"];old,f,r,state=previous(p,s)
    previous_keys={}
    for u,rel,_,_ in reviews(before(old,s)):
        for e in rel["events"]:previous_keys.setdefault(e["child"],[u,e["lane"],e["source"]])
    with ZipFile(f) as z:
        for u in old["blocks"]:
            day,_=member(z,r,f"{s}/shared-P{u:02d}.trace.json.gz")
            for e in day["relations"][str(u)]["events"]:
                if u<t or e["lane"]=="extract":previous_keys.setdefault(e["child"],[u,e["lane"],e["source"]])
            if u>=t:break
        cp=member(z,r,f"{s}/shared-P{t:02d}.checkpoint.json.gz")[0]["final_checkpoint"]
    context=day["calls"][str(t)]["context"];input_keys={kpair(k) for g in ("red","bal") for k in context[g]}
    need(input_keys<=set(previous_keys),"unwitnessed available law")
    cut=day["law_provenance"]["ground_support"][str(t)]["cache_prefix_at_constructor_entry"]
    need(cut<=len(cp["app_cache"]),"future application access")
    q=NativeQuotient(context["tools"],cp["app_cache"][:cut]);h=cases["anchor"]
    order=[h]+sorted(input_keys-{h})+sorted(previous_keys.keys()-input_keys)
    by_key={k:q.form(k) for k in order}
    by_key["primitive-K"]=(((0,("V",0)),("V",1)),("V",0))
    by_key["primitive-S"]=((((1,("V",0)),("V",1)),("V",2)),((("V",0),("V",2)),(("V",1),("V",2))))
    previous_keys["primitive-K"]=[0,"base","K"];previous_keys["primitive-S"]=[0,"base","S"]
    order=["primitive-K","primitive-S",*order]
    carried=set(day["audit"][str(t)]["cycle"]["carried_in_keys"])
    events=day["calls"][str(t)]["events"]
    cases["cases"]=[{"child":z["key"]} for z in events if z["key"] not in previous_keys and
                    any(kpair(a) in carried for a in z["evidence"].get("parent_laws",[]))]
    print("historical pilot",s,"accepted",len(cases["cases"]),"of",len(events),flush=True)
    out=[]
    for row in cases["cases"]:
        k=row["child"];target=q.form(k);result={"child":k,"image":target,"origin":"NO_MATCH_IN_SCOPE"}
        q.cost=0;q.cap=3000000
        for i,prior in enumerate(order):
            try:m=q.match(by_key[prior],target)
            except Bound:
                result.update(origin="INCOMPLETE_BOUND",examined=i);break
            if m is not None:
                result.update(origin="POSSIBLE_INSTANCE",earlier=prior,earlier_record=previous_keys[prior],active_input=prior in input_keys,
                              terms=by_key[prior],substitution={str(g):v for g,v in m.items()},examined=i+1);break
        else:result["examined"]=len(order)
        result["states"]=q.cost;out.append(result);print(s,k,result["origin"],result["states"],result.get("earlier"),flush=True)
    return {"scope":"RETROSPECTIVE_073_PILOT_ONLY","seed":s,"review":t,"snapshot_cut":cut,"prior":len(order),"cases":out}


if __name__=="__main__":
    checks();d=Path(sys.argv[1])
    for s in (54001,54007):
        out=d/f"old-pilot-broad-{s}.json"
        if out.exists():raise ValueError("preserve original assay")
        write(out,probe(s,d))
