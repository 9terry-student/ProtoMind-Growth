"""Exploratory typed-hole comparisons after normalization; not executable rule matching."""
from collections import Counter,defaultdict
from functools import lru_cache
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc053 import lambda_check as L
from fkc054.run import checksum
from fkc058.run import write
from fkc076.retrospective.bounded_beta import Referee
from fkc079.observation import pack
from fkc080.future import sealed_bank
from fkc080.run import plan_for
from fkc080.source import ROOT,PREVIOUS
from .towers import nodes,lambdas,tower

X=("F",0)
E1=("L",X);E2=("L",E1);C=("L",("A",("B",0),X))


def rename(d,e,v):
    labels={v[1]:0}
    def visit(t):
        if t[0]=="F":return ("F",labels.setdefault(t[1],len(labels)))
        if t[0]=="B":return tuple(t)
        return (t[0],*map(visit,t[1:]))
    return visit(d),visit(e)


def plug(t,env):
    if t[0]=="F":return env.get(t[1],t)
    if t[0]=="B":return t
    return (t[0],*(plug(q,env) for q in t[1:]))


def local(t,depth=0):
    if t[0]=="B":return 0<=t[1]<depth
    if t[0]=="F":return t[1]==0
    if t[0]=="L":return local(t[1],depth+1)
    return local(t[1],depth) and local(t[2],depth)


def recipe(d,e):
    head=d;args=[]
    while head[0]=="A":args.append(head[2]);head=head[1]
    need(head==X,"decoder must have its own input at head")
    if e==E1 and len(args)==1:return "K"
    if e==E2 and len(args)==2:return "KK"
    if e==C and len(args)==2 and args[1]==L.K:return "C"
    raise ValueError("outside the three observed recipes")


def prove(d,e):
    # e has no dangling bound variable, so capture-avoiding substitution needs no index shift.
    need(local(e),"nonlocal argument")
    z=plug(d,{0:e});a=Referee(100000).full(z);b=L.norm(z)
    need(a==b==X,"identity failed")
    return recipe(d,e)


def solve(p,t):
    env={};todo=[(p,t)]
    while todo:
        u,v=todo.pop()
        if u[0]=="F" and u[1]:
            if not local(v) or env.setdefault(u[1],v)!=v:return None
        elif u[0] in ("F","B"):
            if u!=v:return None
        elif u[0]!=v[0]:return None
        else:todo.extend(zip(u[1:],v[1:],strict=True))
    return env


@lru_cache(None)
def positions(p):
    if p[0]=="F" and p[1]:return {p[1]:()}
    if p[0] in ("F","B"):return {}
    z={}
    for i,a in enumerate(p[1:],1):
        for label,path in positions(a).items():z.setdefault(label,(i,*path))
    return z


def rebuild(p,t):
    env={}
    for j,path in positions(p).items():
        a=t
        for i in path:
            if a[0] in ("B","F") or i>=len(a):return None
            a=a[i]
        if not local(a):return None
        env[j]=a
    if plug(p,env)==t:return env


def independent(p,t):
    env=solve(p,t)
    need(env==rebuild(p,t),"independent assignment disagreement")
    return env


def templates(w):
    groups=defaultdict(list);types=Counter();samples=Counter()
    for law in w["laws"]:
        k=law["key"];_,v=V.parse_key(k)
        need(law["verified"],"unresolved law")
        for cut in law["cuts"]:
            f,g=cut["D_profile"],cut["E_profile"]
            need(f["status"]=="NAMED" and g["status"]=="RIGID","other configuration in mature data")
            u=rename(f["form"],g["form"],v)
            key=prove(*u);groups[u].append([k,cut["depth"],law["origin"]]);types[key]+=1
            for field in ("examples","input_examples"):
                need(len(f[field])==3 and all(t[-1] for t in f[field]),"tower examples not directly verified")
                samples[field]+=len(f[field])
    return groups,dict(types),dict(samples)


def measure(w,r,t):
    groups,kinds,samples=templates(w)
    forms=list(map(pack,r["forms"]));canon={tuple(h["pair"]):h for h in t["cases"]}
    rows=[];counts=Counter();other=Counter();refuted=Counter()
    for i,j,_,_,truth,_ in r["rows"]:
        d,e=forms[i],forms[j]
        if truth=="IDENTITY" and canon[i,j]["excluded"]:continue
        hits=[]
        for idx,(a,b) in enumerate(groups):
            if b!=e:continue
            env=independent(a,d)
            if env is None:continue
            need(env and plug(a,env)==d and local(d),"unsafe semantic capture")
            ctx=any(X in set(nodes(x)) for x in env.values())
            hits.append({"template":idx,"open_argument_used":ctx,"assignment":{str(l):v for l,v in sorted(env.items())}})
        if truth=="DIFFERENT":
            refuted["concrete_negatives"]+=1
            need(not hits,"semantic template certified a negative")
            continue
        if truth!="IDENTITY":
            refuted["prior_unknowns"]+=1;refuted["unknown_hit"]+=int(bool(hits))
            if hits:rows.append({"pair":[i,j],"old_label":truth,"matches":hits})
            continue
        typ={E1:"K",E2:"KK",C:"C"}.get(e,"other")
        labels=["eligible","E_"+typ]
        if hits:
            labels.extend(["context_allowed","context_"+typ])
            if any(not h["open_argument_used"] for h in hits):labels.extend(["closed","closed_"+typ])
            else:labels.append("context_only")
            need(prove(d,e)==typ,"incorrect direct route")
        else:other[typ]+=1
        counts.update(labels);rows.append({"pair":[i,j],"old_label":truth,"matches":hits})
    book=[{"D":d,"E":e,"supports":supports} for (d,e),supports in groups.items()]
    return {"seed":w["seed"],"types":kinds,"checks":samples,"counts":dict(counts),"unmatched":dict(other),
            "control":dict(refuted),"templates":book,"routes":rows}


def controls():
    y=("F",1);foo=("A",X,y);b=("B",0)
    need(independent(foo,("A",X,("L",b)))=={1:("L",b)} and
         independent(("L",y),("L",b)) is None and
         independent(("A",y,y),("A",X,E1)) is None and independent(("L",y),("L",X))=={1:X},"capture controls")
    need(prove(foo,E1)=="K" and prove(("A",foo,y),E2)=="KK" and prove(("A",("A",X,L.K),y),C)=="C","recipes")
    bad=plug(("A",("A",X,("L",b)),y),{0:C})
    need(Referee(5000).full(bad)==L.norm(bad)==("A",X,y),"K replaced with I must fail")
    return 8


if __name__=="__main__":
    p=plan_for("confirmatory");f=PREVIOUS/p["earlier_table"]
    need(checksum(f)==p["earlier_table_sha256"],"wrong comparison table")
    old=json.loads(f.read_bytes())["results"];records=sealed_bank(p)["results"]
    q=json.loads((ROOT/"retrospective/tower_census.json").read_bytes())["confirmatory"]
    out=[];pool=Counter();profiles=Counter()
    for w,r,t in zip(q,old,records,strict=True):
        need(w["seed"]==r["seed"]==t["seed"],"swapped worlds")
        z=measure(w,r,t);out.append(z);pool.update(z["counts"])
        for a in z["templates"]:profiles[(a["D"],a["E"])]+=len(a["supports"])
        print(r["seed"],len(z["templates"]),z["types"],z["counts"],z["control"],flush=True)
    write(ROOT/"retrospective/semantic_scope.json",{"worlds":out,"counts":dict(pool),"controls":controls(),
          "distinct_joint_forms":len(profiles),"joint_support_counts":sorted(profiles.values(),reverse=True)})
    print(dict(pool),len(profiles),sorted(profiles.values(),reverse=True))
