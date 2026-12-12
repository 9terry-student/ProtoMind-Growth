"""Recover the finite compatibility relation from actual unary equations only."""
from collections import Counter,defaultdict
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.assay import active
from fkc077.space import Algebra,X,only_named
from fkc077.retrospective.splits import enter,splits,reverse
from . import index
from .source import operational
from .checks import independently_cut,check_network,score


def extract(keys):
    """A single literal occurrence, every proper internal cut. Compare an independent descent."""
    for k in sorted(keys):
        if not (k.endswith("==v0") or k.startswith("v0==")):continue
        cuts=list(splits(k));other=independently_cut(k)
        need(len(cuts)==len(set(cuts)) and set(cuts)==set(other) and len(cuts)==len(other),"cut census disagreement")
        for d,e in cuts:yield k,d,e


def exact_factor(a,d,e):
    u,v=a.symbol(d),a.symbol(e)
    if u is not None and v is not None:return u,v


def identify(a,d,e):
    t=enter(d,e);v=a.symbol(t);w=a.symbol(X)
    if v is None:return "CENSORED",None
    if v==w:
        kind,diff=reverse(a,d,e)
        need(kind!="TWO_SIDED","a known proper decoder became invertible")
        return "IDENTITY",[kind,diff]
    for i in a.order:
        z=a.probe(t,i)
        if z is not None and z!=a.values[i]:
            return "DIFFERENT",[i,digest(a.values[i]),digest(z)]
    return "NO_CONCRETE_DIFFERENCE",digest(v)


def display(t):
    return V.size(t),str(V.J(t))


def network(p,s):
    source,h=operational(p,s);w=source["final_checkpoint"];a=Algebra(p,w,w)
    old=index.read(p,s);proofs=old["proofs"];extra=old["extra_observations"]
    known=proofs.keys()|extra.keys();held=active(w)
    need(held<=known,"active claims outside history")
    names={};prior=defaultdict(list);examples=defaultdict(list);terms=defaultdict(list)
    stats=Counter();unknown=[];forms=set()
    for k,d,e in extract(known):
        stats["cuts"]+=1
        need(only_named(d,a.k) and only_named(e,a.k),"unnamed old factor")
        v=exact_factor(a,d,e)
        if v is None:unknown.append([k,V.J(d),V.J(e)]);continue
        l,r=v;forms.update(v)
        age=proofs[k] if k in proofs else extra[k]
        prior[v].append((age[0],k))
        if k not in held:continue
        status,diff=reverse(a,d,e);stats["active_"+status]+=1
        if status!="PROPER":continue
        examples[v].append((age[0],k,diff))
        for role,u,t in (("D",l,d),("E",r,e)):terms[role,u].append((t,k))
    forms=sorted(forms,key=digest)
    need(len(set(map(digest,forms)))==len(forms),"factor label collision")
    names={u:i for i,u in enumerate(forms)};reps={};symbols={}
    for (role,u),values in terms.items():
        t,k=min(values,key=lambda z:(display(z[0]),z[1]));n=names[u]
        need(a.symbol(t)==u,"wrong representative")
        reps[role,n]=t
        symbols.setdefault(role,{})[str(n)]=[V.J(t),k,V.size(t)]
    previous=sorted([names[d],names[e],*min(v)] for (d,e),v in prior.items())
    current=sorted([names[d],names[e],*min(v)] for (d,e),v in examples.items())
    oldpairs={(x[0],x[1]) for x in previous};D=defaultdict(set);E=defaultdict(set)
    for i,j,*_ in current:D[i].add(j);E[j].add(i)
    forecast=[];truth=Counter()
    for i in sorted(D):
        for j in sorted(E):
            if (i,j) in oldpairs:continue
            links=sorted((a0,c) for a0 in D[i] for c in E[j] if a0 in D[c])
            forecast.append([i,j,len(links),list(links[0]) if links else None])
    # All candidates and labels are fixed before any compatibility answer is evaluated.
    frozen=digest(forecast);rows=[]
    for i,j,n,path in forecast:
        label,proof=identify(a,reps["D",i],reps["E",j]);truth[label]+=1
        rows.append([i,j,n,path,label,proof])
    report={"seed":s,"checkpoint":h,"period":p["boundary"],"forms":forms,"symbols":symbols,
            "known":previous,"active":current,"rows":rows,"candidate_digest":frozen,
            "unknown_factors":unknown,"input_order":a.order,"tools":[digest(v) for v in a.values[:a.k]],
            "counts":dict(stats),"truth":dict(truth),"comparisons":dict(a.stats)}
    check_network(report)
    report["scores"]=score(report)
    return report
