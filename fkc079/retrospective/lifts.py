"""Post hoc: characterize the domain revealed by the concentration of successful fillers."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc076.retrospective.bounded_beta import Referee
from fkc079.observation import pack
from fkc079.future import sealed_bank
from fkc079.run import plan_for
from fkc079.source import ROOT

X=("F",0)


def split(t):
    n=0;args=[]
    while t[0]=="L":n+=1;t=t[1]
    while t[0]=="A":args.append(t[2]);t=t[1]
    return n,t,list(reversed(args))


def lift(t):
    n,h,args=split(t)
    if n>0 and h==X and not args:return n


def signature(t):
    n,h,args=split(t);r=len(args)-n
    if h==X and r>0 and args[r:]==[("B",k) for k in reversed(range(n))]:return r


@lru_cache(None)
def terms(size,depth):
    """All normal forms with at most the free input variable, in this finite size range."""
    if size==1:return (X,)+tuple(("B",i) for i in range(depth))
    rows=[]
    for v in terms(size-1,depth+1):
        if v[0]=="A" and v[2]==("B",0) and Referee(10000).absent(v[1]):continue
        rows.append(("L",v))
    for s in range(1,size-1):
        for a,b in product(terms(s,depth),terms(size-1-s,depth)):
            if a[0]!="L":rows.append(("A",a,b))
    return tuple(rows)


def finite():
    total=0;wins=Counter();by_size=[]
    for size in range(1,9):
        xs=terms(size,0);by_size.append(len(xs));need(len(xs)==len(set(xs)),"duplicate term")
        for d in xs:
            need(Referee(100000).full(d)==d,"enumerated redex")
            u=X
            for r in range(1,5):
                u=("L",u);yes=Referee(100000).run(d,u)==X
                need((signature(d)==r)==yes,"finite counterexample")
                total+=1
                if yes:wins[r]+=1
    return {"forms_by_size":by_size,"lift_widths":[1,2,3,4],"comparisons":total,"acceptances":dict(wins)}


def diagnose(r):
    forms=list(map(pack,r["forms"]));degree=Counter(j for i,j,*_ in r["active"])
    cells=defaultdict(set)
    for i,j,n,*_ in r["rows"]:cells[i,degree[j]].add(n>0)
    heights={j:lift(forms[j]) for j in degree if lift(forms[j])}
    treated=Counter();report=[];other=Counter()
    for i,j,n,path,status,q in r["rows"]:
        common=len(cells[i,degree[j]])==2
        if j not in heights:
            if status=="IDENTITY":other["motif" if n else "control"]+=1
            continue
        h=heights[j];sig=signature(forms[i]);good=h==sig
        if status in {"DIFFERENT","IDENTITY"}:need((status=="IDENTITY")==good,"lift discrepancy in previously scored row")
        treated["compatible" if good else "incompatible"]+=1
        treated[status]+=1
        if good:
            side="motif" if n else "control"
            treated["good_"+side]+=1
            if common:treated["matched_good_"+side]+=1
        report.append([i,j,h,sig,n,status,common])
    supports=Counter()
    for i,j,*_ in r["active"]:
        if j in heights:
            need(signature(forms[i])==heights[j],"invalid observed support")
            supports[heights[j]]+=1
    total=Counter()
    for i in map(int,r["symbols"]["D"]):
        v=signature(forms[i])
        if v:total[v]+=1
    return {"seed":r["seed"],"forecast_digest":r["candidate_digest"],"lift_encoders":heights,
            "active_decoder_signatures":dict(total),"active_lift_edges":dict(supports),"missing":dict(treated),
            "non_lift_identity":dict(other),"cases":report}


if __name__=="__main__":
    q={"scope":"POST_HOC_ARGUMENT_ERASURE","controls":finite()};print(q["controls"])
    for c in ("pilot","confirmatory"):
        z=sealed_bank(plan_for(c))
        q[c]=[diagnose(r) for r in z["results"]]
        for r in q[c]:print(r["seed"],r["lift_encoders"],r["active_decoder_signatures"],r["missing"],r["non_lift_identity"])
    write(ROOT/"retrospective"/"lifts.json",q)
