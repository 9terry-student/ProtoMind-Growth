"""An investigator-side census of genuine old forks. No observations or interventions by the learner."""
from collections import Counter
from functools import lru_cache
from fkc045 import verify as V
from fkc053.verify import need
from fkc081.access import visit,put,System
from fkc081.checks import Search
from protomind_core import core as C


def canonical(*terms):
    labels={}
    def ren(t):
        if V.is_var(t):return ("V",labels.setdefault(t[1],len(labels)))
        if V.is_app(t):return ren(t[0]),ren(t[1])
        return t
    return tuple(ren(t) for t in terms)


def token(a,b):
    """Shared renaming, not two independent renamings. Thus (x,x) differs from (x,y)."""
    return min(V.key(*canonical(a,b)),V.key(*canonical(b,a)))


def shift(t,off):
    return V.subst(t,{i:("V",i+off) for i in V.tvars(t)})


def principal(first,second,site):
    """Substitute through the pending equations eagerly. Never bind to a term containing the variable."""
    l,r=first;u,v=second
    delta=1+max(V.tvars(l),default=-1)
    u,v=shift(u,delta),shift(v,delta)
    part=V.get_at(u,site)
    need(part is not None and not V.is_var(part),"not a structural site")
    work=[(l,part)];answer=(u,v,put(u,site,r))
    while work:
        a,b=work.pop(0)
        if a==b:continue
        if V.is_var(b):a,b=b,a
        if V.is_var(a):
            if a[1] in V.tvars(b):return None
            def rep(z):
                if a==z:return b
                if V.is_app(z):return rep(z[0]),rep(z[1])
                return z
            answer=tuple(rep(z) for z in answer)
            work=[(rep(c),rep(d)) for c,d in work]
        elif V.is_app(a) and V.is_app(b):
            work.extend(zip(a,b,strict=True))
        else:return None
    return canonical(*answer)


def alternative(first,second,site):
    l,r=map(V.J,first);u,v=map(V.J,second)
    off=max(C.pat_vars(l),default=-1)+1
    u,v=C._shift_vars(u,off),C._shift_vars(v,off)
    sub=u
    for i in site:sub=sub[i]
    result=C._unify_pats(l,sub)
    if result is None:return None
    triple=[V.T(C._apply_sub(a,result)) for a in (u,v,C._rep_path(u,site,r))]
    # Joint alpha-normalization using a separate first-visit routine.
    normal,rest,_=V.norm_law(triple[0],(triple[1],triple[2]))
    return normal,rest[0],rest[1]


def head(t):
    while V.is_app(t):t=t[0]
    return t if type(t) is int else None


def options(inner,outer,counters):
    """Identical literal heads are necessary unless one applied spine starts with a variable."""
    groups={};wild=[]
    for i,x in inner:
        k=head(x[0])
        if k is None:wild.append((i,x))
        else:groups.setdefault(k,[]).append((i,x))
    for j,y in outer:
        for site,sub in visit(y[0]):
            if not V.is_app(sub):continue
            h=head(sub);pool=inner if h is None else groups.get(h,[])+wild
            counters["app_site_pair_tests"]+=len(inner)
            counters["literal_head_exclusions"]+=len(inner)-len(pool)
            for i,x in pool:yield i,x,j,y,site


class Old:
    def __init__(self,keys,steps):
        self.sys=System(keys);self.check=Search(keys);self.limit=steps
        self.off=lru_cache(maxsize=50000)(self.walk)

    def require(self,a,k,path,b):
        need((k,0,path,b) in self.check.reductions(a) and (k,0,path,b) in set(self.sys.moves(a)),"bad branch")

    def walk(self,term):
        trail=[];t=term
        for _ in range(self.limit+1):
            row=self.sys.step(t)
            if row is None:
                need(not self.check.reductions(t),"unresolved old sink")
                return t,trail
            if len(trail)==self.limit:return None,trail
            y=V.T(row["result"]);self.require(t,row["key"],tuple(row["position"]),y)
            t=y;trail.append(row)
        raise AssertionError("unreachable")


def census(row,p):
    keys=row["online"];small=[];young=[];old=[]
    counts=Counter()
    for k in keys:
        x,y=V.parse_key(k)
        need(V.is_app(x) and V.tvars(y)<=V.tvars(x),"bad online direction")
        if V.size(x)>p["max_lhs"]:continue
        item=(k,(x,y));small.append(item)
        (young if row["origins"][k][0]==row["period"] else old).append(item)
    counts.update(small=len(small),latest=len(young),older=len(old),ordered_pairs=2*len(young)*len(old))
    paths=Old(keys,p["old_limit"]);records=[];pairs=set();bounded=[]
    for one,two in ((young,old),(old,young)):
        for i,x,j,y,site in options(one,two,counts):
            counts["joint_tests"]+=1
            joint=principal(x,y,site)
            need(joint==alternative(x,y,site),"independent unification disagrees")
            if joint is None:continue
            counts["unified"]+=1
            w,a,b=joint
            if a==b:counts["same_branch"]+=1;continue
            if max(V.size(a),V.size(b))>p["max_child"]:counts["large_branch"]+=1;continue
            if not V.tvars(a) and not V.tvars(b):counts["closed_branches"]+=1;continue
            paths.require(w,j,(),a);paths.require(w,i,site,b)
            u,following_a=paths.off(a);v,following_b=paths.off(b)
            evidence={"parents":[i,j],"inner_site":list(site),"source":V.J(w),"first":[V.J(a),V.J(b)],
                      "continuations":[following_a,following_b]}
            if u is None or v is None:
                counts["bounded"]+=1;bounded.append(evidence);continue
            if u==v:counts["same_sink"]+=1;continue
            if not V.tvars(u) and not V.tvars(v):counts["closed_sinks"]+=1;continue
            if V.is_var(u) and V.is_var(v):counts["only_variables"]+=1;continue
            label=token(u,v);pairs.add(label)
            records.append(dict(evidence,sinks=[V.J(u),V.J(v)],identity=label))
    counts.update(witnesses=len(records),sink_pairs=len(pairs))
    need(counts["app_site_pair_tests"]==counts["literal_head_exclusions"]+counts["joint_tests"] and
         counts["unified"]==sum(counts[k] for k in ["same_branch","large_branch","closed_branches","bounded",
             "same_sink","closed_sinks","only_variables","witnesses"]),"incomplete partition")
    return {"counts":dict(counts),"forks":records,"bounded":bounded}
