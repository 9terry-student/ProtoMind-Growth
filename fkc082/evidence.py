"""Reconstruct old branch witnesses without access to actual new outcomes, then test continuation."""
from functools import lru_cache
from fkc045 import verify as V
from fkc053.verify import need
from fkc081.access import Assay
from fkc081.checks import Search
from .overlap import token,alternative


def paths(row):
    w=V.T(row["source"]);a,b=map(V.T,row["first"]);k,j=row["parents"]
    steps=[(w,j,(),a),(w,k,tuple(row["inner_site"]),b)]
    for v,tail,sink in zip((a,b),row["continuations"],row["sinks"],strict=True):
        for z in tail:
            t=V.T(z["result"]);steps.append((v,z["key"],tuple(z["position"]),t));v=t
        need(v==V.T(sink),"disconnected endpoint")
    return steps


def compatible(wit,receipt):
    """Must be this ordered pair, with the immediate critical overlap conclusion up to joint renaming."""
    ex=receipt if receipt["lane"]=="expand" else receipt.get("applied_to")
    return bool(ex and ex["source"]=="crit_pair" and ex["parents"]==wit["parents"] and ex["explicit"]==[0,1]
                and token(*V.parse_key(ex["key"]))==token(*map(V.T,wit["first"])))


def source_and_events(p,row,wit,old,old_search):
    a,b=map(V.T,wit["first"]);w=V.T(wit["source"]);u,v=map(V.T,wit["sinks"]);i,j=wit["parents"]
    site=tuple(wit["inner_site"]);x=V.parse_key(i);y=V.parse_key(j);times=sorted(row["origins"][k][0] for k in [i,j])
    need(i!=j and times[0]<times[1]==p["boundary"] and max(V.size(x[0]),V.size(y[0]))<=p["max_lhs"] and
         alternative(x,y,site)==(w,a,b) and a!=b and max(V.size(a),V.size(b))<=p["max_child"] and
         u!=v and token(u,v)==wit["identity"] and (V.tvars(u) or V.tvars(v)) and not (V.is_var(u) and V.is_var(v)),
         "ineligible old disagreement")
    steps=paths(wit)
    for n,(l,k,pos,r) in enumerate(steps):
        need((k,0,pos,r) in old_search.reductions(l),"illegal old witness")
        if n>=2:need(old.step(l)=={"key":k,"position":list(pos),"result":V.J(r)},"nonpriority continuation")
    for z,tail in zip((u,v),wit["continuations"],strict=True):
        need(len(tail)<=p["old_limit"] and old.step(z) is None and not old_search.reductions(z),"nonterminal endpoint")
    return steps


def after(t,system,check,limit):
    route=[]
    for n in range(limit+1):
        q=system.step(t)
        if q is None:
            need(not check.reductions(t),"missed move on new endpoint")
            return {"terminal":V.J(t),"steps":route}
        if n==limit:return {"terminal":None,"steps":route}
        u=V.T(q["result"]);need((q["key"],0,tuple(q["position"]),u) in check.reductions(t),"not a new step")
        route.append(q);t=u
    raise AssertionError("finite horizon")


def mapping(w,order,n):
    names=sorted(V.tvars(w));need(len(names)<=len(order),"insufficient named tools")
    return {v:order[(i+n)%len(order)] for i,v in enumerate(names)}


def ground(p,wit,steps,src,dst,key,old,post,old_ind,new_ind,order):
    """Cyclic distinct assignments, stopping at the first concrete retained one-step witness."""
    common=V.T(wit["source"]);trials=[]
    for n in range(len(order)):
        env=mapping(common,order,n);a=V.subst(src,env);b=V.subst(dst,env)
        before=[old.step(t) for t in (a,b)]
        next_a=post.step(a);next_b=post.step(b)
        for t,z in zip((a,b),before,strict=True):need((z is None)==(not old_ind.reductions(t)),"closed old status")
        need((next_b is None)==(not new_ind.reductions(b)),"closed terminality")
        yes=bool(a!=b and not any(before) and next_a and next_a["key"]==key and V.T(next_a["result"])==b and not next_b)
        trials.append({"offset":n,"before":before,"step":next_a,"target":next_b,"success":yes})
        if yes:
            need((key,0,tuple(next_a["position"]),b) in new_ind.reductions(a),"unavailable claimed closed step")
            for l,k,pos,r in steps:
                z=V.subst(l,env);action=(k,0,pos,V.subst(r,env))
                need(action in old_ind.reductions(z) and action in new_ind.reductions(z),"lost closed old path")
            break
    return trials


class Comparison:
    def __init__(self,p,earlier,cp,algebra,rules,balances,prior,events):
        self.p=p;self.row=earlier;self.ax=Assay(earlier,cp,algebra)
        self.now=set(rules);self.prior=prior;self.events=events
        self.old_ind=Search(earlier["online"]);self.new_ind=Search(rules)
        self.later=lru_cache(maxsize=30000)(lambda t:after(t,self.ax.present,self.new_ind,p["new_limit"]))
        self.b0={token(*V.parse_key(k)) for k in earlier["balanced"]}
        self.b1={token(*V.parse_key(k)) for k in balances}

    def examine(self,j,wit):
        ax=self.ax;old=self.old_ind;new=self.new_ind
        steps=source_and_events(self.p,self.row,wit,ax.old,old)
        u,v=map(V.T,wit["sinks"]);idn=wit["identity"]
        lost=sorted({k for _,k,_,_ in steps if k not in self.now})
        for a,k,path,b in steps:
            need(((k,0,path,b) in new.reductions(a))==(k in self.now),"step survival mismatch")
        routes=[self.later(u),self.later(v)]
        limits=any(t["terminal"] is None for t in routes)
        same=not limits and routes[0]["terminal"]==routes[1]["terminal"]
        item={"index":j,"identity":idn,"lost":lost,"old_balanced":idn in self.b0,"now_balanced":idn in self.b1,
              "routes":routes,"bounded":limits,"same":same,"bridge":None,"trials":[],"H1":False,"H2":False}
        for side,(src,dst) in enumerate(((u,v),(v,u))):
            path=routes[side]["steps"];other=routes[1-side]["steps"]
            if len(path)!=1 or other or V.T(path[0]["result"])!=dst:continue
            k=path[0]["key"];first=k not in self.prior
            if first:need(k in self.events and k in self.now,"missing actual return")
            receipt=self.events[k][0] if first else None
            link=bool(receipt and compatible(wit,receipt))
            exact=not path[0]["position"] and token(*V.parse_key(k))==idn
            info={"side":side,"key":k,"first":first,"receipt":receipt,"same_overlap":link,
                  "exact":exact,"proof":"NOT_ELIGIBLE"}
            item["bridge"]=info
            if lost or not first:break
            raw={x for l,m,q,r in steps for x in (l,r)}
            forms=[ax.form(t) for t in sorted(raw,key=V.skey)]
            checked=[ax.valid(y) for y in sorted({k}|{m for _,m,_,_ in steps})]
            if any(q is None for q in forms) or not all(checked):
                info["proof"]="UNRESOLVED";break
            need(all(q==forms[0] for q in forms),"non-equivalent branches")
            info.update(proof="DUAL",form=forms[0]);item.update(H1=True,H2=bool(link and exact))
            item["trials"]=ground(self.p,wit,steps,src,dst,k,ax.old,ax.present,old,new,self.row["input_order"])
            break
        return item
