"""An exploratory infinite family from the specific 54101 preservation witness.

This file does not run learning or change the registered verdict.
"""
import json
from collections import Counter
from zipfile import ZipFile
from fkc045 import verify as V
from fkc053.verify import raw,need
from fkc058.run import write
from fkc077.space import X,Algebra
from fkc081.access import Assay,exact,visit
from fkc081.checks import Search
from fkc083.source import ROOT,operational,member
from fkc083.run import plan_for
from fkc083.future import sealed_bank
from fkc083.index import read
from fkc083.reach import Closure,decide,full_check

Y=("V",1)
P=V.key((X,X),(4,X))
G=V.key(((X,Y),(X,Y)),(4,(X,Y)))
L=V.key((X,((22,X),(22,X))),(7,(22,X)))
M=V.key((X,(4,(22,X))),(7,(22,X)))
W=V.key((X,((5,X),(5,X))),(17,(3,(22,X))))
C=V.key((X,(4,(5,X))),(17,(3,(22,X))))


def full(keys,t):
    out=set()
    for k in keys:
        a,b=V.parse_key(k)
        for pos,v in visit(t):
            env={}
            if V.match(a,v,env):out.add((k,0,pos,V.put_at(t,pos,V.subst(b,env))))
    return out


def expected(n):
    # n >= 2: lambda x2 ... xn z. z (lambda p q. q (x2 x3 ... xn p)).
    b=lambda i:("B",i)
    u=b(n+1)
    for j in range(n,2,-1):u=("A",u,b(j))
    u=("A",u,b(1))
    value=("A",b(0),("L",("L",("A",b(0),u))))
    for _ in range(n):value=("L",value)
    return value


def show():
    p=plan_for("confirmatory");s=54101;t=p["periods"];root=ROOT/"results"
    old=sealed_bank(p)["results"][0];need(old["seed"]==s,"seed")
    result=json.loads((root/"confirmatory_verification.json").read_bytes())["lineages"][0]
    arc=json.loads((root/"confirmatory_archive_receipts.json").read_bytes())[0]
    start,h=operational(p,s)
    with ZipFile(root/arc["name"]) as z:
        after,_=member(z,arc,f"{s}/shared-P{t}.checkpoint.json.gz")
        log,_=member(z,arc,f"{s}/shared-P{t}.trace.json.gz")
    need(after["state_digest"]==result["end_state_digest"] and h==result["initial_checkpoint_sha256"],"different states")
    z=result["future"]["trial"];before=start["final_checkpoint"];final=after["final_checkpoint"]
    prior=old["online"];present=z["online"];bal=list(map(raw,final["online_theory"]["active_bal"]))
    need(present==list(map(raw,final["online_law_snapshot"]["laws"])) and {G,M}<=set(z["N"])
         and P in old["balanced"] and P in bal and C in bal and L in result["future"]["scores"]["dependent_keys"]
         and z["dropped"][W]["transfer"]["status"]=="NO","changed witness")
    ax=Assay(old,final,Algebra(p,before,final));a=Search(prior);b=Search(present)
    ev=log["relations"][str(t)]["events"];data=read(p,s);known=data["proofs"].keys()|data["extra_observations"].keys()
    need(ev[11]["source"]=="shared_abs" and ev[23]["source"]=="iter_lift" and ev[23]["child"]==G
         and ev[23]["parents"]==[ev[11]["child"]] and ev[11]["child"] not in known
         and ev[234]["parents"]==[L,G] and ev[234]["child"]==M and ev[230]["parents"]==[W,G] and ev[230]["child"]==C,
         "wrong actual ancestry")
    support=[r[1][0] for r in ev[11]["typed"]["threshold_roles"]]
    need(support==[V.key(((22,i),(22,i)),(4,(22,i))) for i in (1,28)] and
         all(ax.valid(k) for k in [P,G,L,M,W,C,ev[11]["child"],*support]),"invalid laws")
    diag=Counter()
    for e in ev:
        if G not in e["parents"]:continue
        status="RED" if e["child"] in present else "BAL" if e["child"] in bal else "INACTIVE"
        diag[e["lane"]+"/"+status]+=1
    probes={};x0,x2=V.parse_key(L);x1=V.parse_key(M)[0]
    need(exact(ax.old.step(x0),L,x2) and ax.present.step(x0)=={"key":G,"position":[1],"result":V.J(x1)}
         and exact(ax.present.step(x1),M,x2),"priority witness")
    for banned in (G,M):
        machine=Closure([k for k in present if k!=banned],p["max_states"],p["max_term"])
        u=decide(machine,L);full_check(u,L,machine.other);probes[banned]=u
    w0,w2=V.parse_key(W);w1=V.parse_key(C)[0]
    need((G,0,(1,),w1) in b.reductions(w0) and w2==V.parse_key(C)[1] and
         (P,0,(),V.parse_key(G)[1]) in Search(old["balanced"],True).reductions(V.parse_key(G)[0]),"lost equality")
    depth=max(len(site) for k in prior+present for site,_ in visit(V.parse_key(k)[0]))
    y=8;examples=[];forms={str(i):ax.form(i) for i in [4,8,22]}
    need(forms=={"4":("L",("A",("B",0),("B",0))),"8":("L",("L",("A",("B",0),("B",1)))),
          "22":("L",("L",("L",("A",("B",2),("A",("B",1),("B",0))))))},"wrong tool forms")
    need(not a.reductions(y) and not b.reductions(y),"nonliteral base")
    for n in range(1,max(10,depth+3)+1):
        y=(22,y);x=(y,y);out=(4,y)
        need(a.reductions(x)==full(prior,x)==set() and b.reductions(x)==full(present,x)=={(G,0,(),out)}
             and ax.old.step(x) is None and exact(ax.present.step(x),G,out),"infinite family premise")
        semantic=ax.form(x);need(semantic==ax.form(out) is not None and semantic==expected(n+1),"normal form formula")
        examples.append({"n":n,"source":V.J(x),"result":V.J(out),"normal_form":semantic})
    out={"history":s,"forms":forms,"max_pattern_depth":depth,"old_count":len(prior),"new_count":len(present),
         "ground_checks":examples,"old_balanced":[P,old["origins"][P]],"lost_old":[L,old["origins"][L]],
         "lost_direction_only":[W,old["origins"][W]],"present_balanced":C,"support_was_known":[k in known for k in support],
         "registered_dependent":L,"single_deletions":probes,"G_child_occurrences":dict(diag),
         "events":{str(i):ev[i-1] for i in [12,24,231,235]},"current_priority":[ax.present.step(x0),ax.present.step(x1)]}
    write(ROOT/"retrospective/diagonal.json",out)
    print("diagonal",depth,len(examples),{k:v["status"] for k,v in probes.items()},dict(diag))


if __name__=="__main__":show()
