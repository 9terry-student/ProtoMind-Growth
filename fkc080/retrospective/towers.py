"""Mathematical side study only. Can an observed rule imply infinitely many distinct routes?"""
from collections import Counter
from functools import lru_cache
from itertools import product
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc053 import lambda_check as L
from fkc058.run import write
from fkc075.retrospective.lazy_sk import Bound
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc077.space import X
from fkc077.retrospective.splits import enter
from fkc080.coverage import assigned,alternatives
from fkc080.future import sealed_bank
from fkc080.run import plan_for
from fkc080.schema import Archive,certify
from fkc080.source import ROOT


def paths(t,v):
    if t==v:return [()]
    if not V.is_app(t):return []
    return [(j,)+r for j,h in enumerate(t) for r in paths(h,v)]


def splice(t,p,v):
    if not p:return v
    a,b=t
    return (splice(a,p[1:],v),b) if p[0]==0 else (a,splice(b,p[1:],v))


def nodes(t):
    yield t
    if t[0]=="A":yield from nodes(t[1]);yield from nodes(t[2])
    if t[0]=="L":yield from nodes(t[1])


def lambdas(t):return sum(u[0]=="L" for u in nodes(t))


def tower(n):
    need(n>=0,"too few binders")
    t=("L",("B",0))
    for _ in range(n):t="L",t
    return t


def sk(n,k):
    t=((k+1,k),k)
    for _ in range(n):t=(k,t)
    return t


def skeleton(t,parameters):
    """Freeze maximal parameter-headed spines as fresh inert markers, then contract outer eta."""
    arities=[]
    def fold(u):
        args=[]
        while u[0]=="A":
            args.append(u[2]);u=u[1]
        if u[0]=="F" and u[1] in parameters:
            arities.append(len(args));return ("F",-len(args)-1)
        if u[0]=="L":
            need(not args,"not a beta-normal form")
            return ("L",fold(u[1]))
        need(u[0] in ("F","B") and u[1]>=0,"not inert")
        for q in reversed(args):u=("A",u,fold(q))
        return u
    raw=fold(t)
    if not arities:return None
    skel=Referee(100000).full(raw)
    used=sorted(-v[1]-1 for v in nodes(skel) if v[0]=="F" and v[1]<0)
    need(used==sorted(arities),"lost parameter spine")
    need(not any(x[0]=="A" and x[1][0]=="F" and x[1][1]<0 for x in nodes(skel)),"marker exposed as operator")
    return {"skeleton":skel,"arities":used,"start":max(used)+1,"slope":len(used),
            "intercept":lambdas(skel)+sum(1-j for j in used)}


def insert(t,n):
    if t[0]=="F" and t[1]<0:return tower(n+t[1]+1)
    if t[0] in ("B","F"):return t
    return (t[0],*(insert(u,n) for u in t[1:]))


def material(t,p,n):
    out=insert(p["skeleton"],n)
    need(lambdas(out)==p["slope"]*n+p["intercept"],"affine law")
    def subst(u):
        if u[0]=="F" and u[1] in t[1]:return tower(n)
        if u[0] in ("F","B"):return u
        return (u[0],*(subst(q) for q in u[1:]))
    need(Referee(100000).full(subst(t[0]))==out,"symbolic prediction failed")
    return out


def controls():
    x=("F",0);y=("F",1);b=("B",0)
    # Maximal nesting, multiple occurrences, and a new outer eta contraction.
    terms=[y,("A",y,("A",y,y)),("A",("A",x,y),("A",y,x)),("L",("A",("A",x,("A",y,b)),b))]
    cases=[]
    for t in terms:
        p=skeleton(t,{1});results=[lambdas(material((t,{1}),p,n)) for n in range(p["start"],p["start"]+5)]
        cases.append([p["slope"],p["intercept"],results])
    need([z[:2] for z in cases]==[[1,1],[1,0],[2,1],[1,0]] and skeleton(x,{1}) is None,"synthetic control")
    return cases


class Census:
    def __init__(self,book):
        self.a=book.a;self.book=book;self.stats=Counter()
        self.nf=lru_cache(maxsize=24000)(self.normalize)
        self.factor=lru_cache(maxsize=3000)(self.describe)

    def normalize(self,t):
        a=self.a;free=bool(V.tvars(t))
        try:
            left=a.m.normal(t,budget=a.sl if free else a.gl)
            right=Referee(a.sr if free else a.gr).full(L.lower(t,a.values))
            need(left==right,"two direct evaluators disagree")
            self.stats["two_nfs"]+=1
            return left
        except (Bound,Censored,RecursionError):
            self.stats["unresolved_nfs"]+=1
            return None

    def samples(self,u,v,t,params,p):
        checks=[];k=self.a.k
        for n in range(p["start"],p["start"]+3):
            expect=material((t,params),p,n)
            y=sk(n,k)
            need(self.nf(y)==tower(n),"not pure S/K tower")
            env={j:(y if j in params else v) for j in V.tvars(u)}
            actual=self.nf(V.subst(u,env))
            if actual is not None:need(actual==expect,"direct and predicted forms differ")
            checks.append([n,lambdas(expect),digest(expect),actual is not None])
        need(len({r[2] for r in checks})==3,"three distinct normal forms required")
        return checks

    def describe(self,u,v):
        p=V.tvars(u)-{v[1]};t=self.nf(u)
        if t is None:return {"status":"UNRESOLVED"}
        z=skeleton(t,p)
        if z is None:return {"status":"RIGID","form":t}
        checks=self.samples(u,v,t,p,z)
        out={"status":"OPEN","form":t,"profile":z,"examples":checks,"unresolved_inputs":[]}
        for i in self.a.order:
            a=V.subst(u,{j:(i if j==v[1] else ("V",j)) for j in V.tvars(u)})
            b=self.nf(a)
            if b is None:out["unresolved_inputs"].append(i);continue
            g=skeleton(b,p)
            if g is None:continue
            trials=self.samples(a,v,b,p,g)
            if all(row[-1] for row in trials):
                out.update(status="NAMED",input=i,input_eid=self.a.ids[i],input_form=b,input_profile=g,input_examples=trials)
                break
            out["unresolved_inputs"].append(i)
        return out


def structural(book,r,forms,reps):
    stats=Counter();examples=[]
    for row in r["cases"]:
        if row["excluded"]:continue
        d,e=row["pair"];pairs=list(product(reps["D",d],reps["E",e]))
        need(len(pairs)==row["spellings"],"wrong number of combinations")
        ok=[]
        for a,b in pairs:
            word,=paths(enter(a,b),X);ok.append(word in forms)
        stats.update(routes=1,canonical_word=int(ok[0]),any_word=int(any(ok)),spellings=len(ok),compatible_spellings=sum(ok))
        if ok[0] and not row["active"] and not examples:
            u=enter(*pairs[0]);word,=paths(u,X)
            examples.append({"pair":row["pair"],"target":V.J(u),"word":list(word),"compatible_laws":forms[word]})
        need((not row["active"] or ok[0]) and (not row["all_spellings"] or any(ok)),"path-word contradiction")
    return {"counts":dict(stats),"example":examples}


def census(p,r):
    rec,cp,history=assigned(p,r["seed"]);book=Archive(p,cp,history);trial=Census(book)
    expected=[]
    for k in sorted(book.held):
        u,v=V.parse_key(k)
        if V.is_var(v) and v[1] in V.tvars(u) and len(V.tvars(u))>=2:expected.append(k)
    need(expected==[x[0] for x in book.active_rules] and len(expected)==r["book"]["active_schemas"],"multi-variable schema filter")
    rows=[];forms={};stats=Counter()
    for k,u,v in book.active_rules:
        word=paths(u,v);proof=certify(book.a,u,v)
        row={"key":k,"origin":history["proofs"][k],"position":book.positions.get(k),"verified":proof,
             "occurrences":len(word),"cuts":[]};rows.append(row);stats["active"]+=1
        if len(word)!=1:stats["not_single"]+=1;continue
        w,=word;forms.setdefault(w,[]).append(k)
        if not proof:stats["unknown_laws"]+=1;continue
        if len(w)<2:stats["no_cut"]+=1;continue
        for j in range(1,len(w)):
            e=V.get_at(u,w[:j]);d=splice(u,w[:j],v)
            need(V.is_app(d) and V.is_app(e) and splice(d,w[:j],e)==u,"not a proper cut")
            left=trial.factor(d,v);right=trial.factor(e,v)
            labels=[left["status"],right["status"]]
            stats["cuts"]+=1;stats[" / ".join(labels)]+=1
            varied=any(a in ("OPEN","NAMED") for a in labels)
            named="NAMED" in labels
            fixed="RIGID" in labels
            stats["open_unbounded"]+=int(varied);stats["named_unbounded"]+=int(named)
            stats["fixed_opposite"]+=int(fixed and varied);stats["named_fixed"]+=int(named and fixed)
            row["cuts"].append({"depth":j,"D":V.J(d),"E":V.J(e),"D_profile":left,"E_profile":right})
        for tag,fn in (("unbounded_laws",lambda z:any(a in {"NAMED","OPEN"} for a in z)),
                       ("named_laws",lambda z:"NAMED" in z),("fixed_named_laws",lambda z:"NAMED" in z and "RIGID" in z)):
            stats[tag]+=int(any(fn([h["D_profile"]["status"],h["E_profile"]["status"]]) for h in row["cuts"]))
    guard=structural(book,r,forms,alternatives(rec,book))
    return {"seed":r["seed"],"period":r["period"],"laws":rows,"counts":dict(stats),"checks":dict(trial.stats),"paths":guard}


def main():
    out={"synthetic":controls()}
    for c in ("pilot","confirmatory"):
        p=plan_for(c);bank=sealed_bank(p);out[c]=[]
        for r in bank["results"]:
            z=census(p,r);out[c].append(z)
            print(z["seed"],z["counts"],z["checks"],z["paths"]["counts"],flush=True)
    write(ROOT/"retrospective/tower_census.json",out)


if __name__=="__main__":main()
