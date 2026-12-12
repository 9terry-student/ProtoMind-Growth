"""Registered descriptive analysis: cancelling an arbitrary consumer by old identities.

No findings here enter H1/H2. The proof may use intermediates outside U.
"""
import argparse,json
from collections import Counter
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra,X
from fkc081.access import Assay
from fkc083.reach import Closure,decide,YES,full_check
from .finite import terms
from .source import ROOT,operational,member
from .future import sealed_bank
from .run import plan_for

Y=("V",1)


def prefix(t):
    args=[]
    while V.is_app(t):t,x=t;args.append(x)
    return t,list(reversed(args))


def compare_args(k):
    l,r=V.parse_key(k);h,a=prefix(l);f,b=prefix(r)
    if h!=f or not V.is_var(h) or len(a)!=len(b) or not a:return []
    if any(h[1] in V.tvars(x) for x in a+b):return []
    return [(len(a),i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]


def witnesses(row):
    identity=[];project=[]
    for k in row["online"]:
        a,b=V.parse_key(k)
        if b==X and V.is_app(a):
            if a[1]==X and not V.tvars(a[0]):identity.append(k)
            if a[1]==Y and V.is_app(a[0]) and a[0][1]==X and not V.tvars(a[0][0]):project.append(k)
    order=lambda k:(row["origins"][k][0],k)
    return min(identity,key=order,default=None),min(project,key=order,default=None)


def compare_route(k,i,identity,project,search,system):
    e=V.parse_key(identity)[0][0];u=V.parse_key(project)[0][0][0]
    sides=V.parse_key(k);h,values=prefix(sides[0]);n=len(values)
    need(n-i in (1,2),"no such selector")
    selector=e if i==n-1 else u
    for _ in range(i):selector=(u,selector)
    steps=[(project,(0,)*(n-j-1)) for j in range(i)]+[(identity if i==n-1 else project,())]
    def prove(t):
        env={a:("V",a) for a in V.tvars(t)};env[h[1]]=selector
        v=V.subst(t,env);start=v;chain=[]
        for rule,position in steps:
            pattern,rhs=V.parse_key(rule);scope={}
            need(V.match(pattern,V.get_at(v,position),scope),"projection unavailable")
            w=V.put_at(v,position,V.subst(rhs,scope));move=(rule,0,position,w)
            need(move in search.reductions(v) and move in set(system.moves(v)),"wrong selector edge")
            chain.append([rule,list(position),V.J(w)]);v=w
        need(v==prefix(t)[1][i],"wrong argument")
        return {"start":V.J(start),"steps":chain}
    return {"selector":V.J(selector),"branches":[prove(t) for t in sides]}


def investigate(p,r,x,arc):
    s=r["seed"];f=x["future"];trial=f["trial"];Q=trial["terminal"]
    inventory=set(r["active_red"]+r["balanced"]);later=set(Q["active_red"]+Q["balanced"])
    U=terms(inventory|later);pos={u:i for i,u in enumerate(U)};d=trial["gained"]["certificates"]["all"]
    need(d["domain"]==digest(list(map(V.J,U))) and f["trial_digest"]==digest(trial),"comparison integrity")
    carriers=[(k,t) for k in sorted(inventory) for t in compare_args(k)]
    ident,proj=witnesses(r);counts=Counter(components=len(carriers),laws=len({k for k,t in carriers}))
    out={"seed":s,"identity":ident,"projection":proj,"records":[]}
    if not ident or not proj:
        out["counts"]={**counts,"no_joint_roles":len(carriers)};return out
    before,h=operational(p,s)
    with ZipFile(ROOT/"results"/arc["name"]) as z:cp,_=member(z,arc,f"{s}/shared-P{p['periods']}.checkpoint.json.gz")
    need(cp["state_digest"]==x["end_state_digest"] and h==x["initial_checkpoint_sha256"],"different continuation")
    ax=Assay(r,cp["final_checkpoint"],Algebra(p,before["final_checkpoint"],cp["final_checkpoint"]))
    ob=Closure(r["online"],p["max_states"],p["max_term"]);new=Closure(Q["online"],p["max_states"],p["max_term"])
    for k,(m,i,u,v) in carriers:
        z={"context":k,"arity":m,"index":i,"component":V.key(u,v),"origin":r["origins"][k]}
        out["records"].append(z)
        if m-i>2:counts["unsupported_position"]+=1;continue
        route=compare_route(k,i,ident,proj,ob.other,ob.interpreter)
        z["witness"]=route;good=all(ax.valid(h) for h in (k,ident,proj,z["component"]))
        z["semantics"]="DUAL" if good else "UNKNOWN";counts["proved"]+=1
        if good:counts["dual"]+=1
        inside=d["labels"][pos[u]]==d["labels"][pos[v]];z["within_U"]=inside
        if not inside:counts["requires_larger_language"]+=1
        directions=[]
        for j,key in enumerate([V.key(u,v),V.key(v,u)]):
            a=decide(ob,key);b=decide(new,key)
            full_check(a,key,ob.other);full_check(b,key,new.other)
            if a["status"] in YES:counts["directions_already_available"]+=1
            elif a["status"]=="NO":
                counts["directions_blocked"]+=1
                if b["status"] in YES:counts["directions_unlocked"]+=1
            match=V.key(*V.norm_law(*V.parse_key(key))[:2])
            first=trial["gained"]["claims"].get(match,{}).get("first_receipt")
            directions.append({"key":key,"before":a,"after":b,"normalized":match,"first_receipt":first})
        z["directions"]=directions
    out["counts"]=dict(counts)
    return out


def run(cohort):
    p=plan_for(cohort);root=ROOT/"results";bank=sealed_bank(p)["results"]
    reports=json.loads((root/f"{cohort}_verification.json").read_bytes())["lineages"]
    arcs=json.loads((root/f"{cohort}_archive_receipts.json").read_bytes())
    rows=[]
    for r,x,a in zip(bank,reports,arcs,strict=True):
        need(r["seed"]==x["seed"]==a["seeds"][0],"misordered history")
        w=investigate(p,r,x,a);rows.append(w)
        print(w["seed"],w["counts"],flush=True)
    write(root/f"{cohort}_cancellation.json",rows)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=["pilot","confirmatory"])
    run(a.parse_args().cohort)
