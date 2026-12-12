"""Separate graph construction and conservative exact-arithmetic matching."""
from collections import Counter,defaultdict
from fractions import Fraction
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need

X=("V",0)
UNCERTAIN={"CENSORED","NO_CONCRETE_DIFFERENCE"}
STATUSES=UNCERTAIN|{"IDENTITY","DIFFERENT"}


def independently_cut(k):
    a,b=V.parse_key(k)
    if a==X:a,b=b,a
    def occurrences(t):
        if V.is_var(t):return int(t==X)
        if type(t) is int:return 0
        return occurrences(t[0])+occurrences(t[1])
    def replace(t,path):
        if not path:return X
        j=path[0];v=list(t);v[j]=replace(t[j],path[1:]);return tuple(v)
    if b!=X or V.tvars(a)!={0} or occurrences(a)!=1:return []
    out=[]
    def descend(t,path):
        if V.is_app(t):
            if path and occurrences(t)==1:out.append((replace(a,path),t))
            for j,z in enumerate(t):
                if V.tvars(z):descend(z,path+(j,))
    descend(a,())
    return out


def census(edges):
    dec=defaultdict(set);enc=defaultdict(set)
    for i,j in edges:dec[i].add(j);enc[j].add(i)
    out=defaultdict(list)
    for c,a in edges:
        for i in enc[a]-{c}:
            for j in dec[c]-{a}:
                if (i,j) not in edges:out[i,j].append((a,c))
    return dec,enc,out


def check_network(rec):
    known={(i,j) for i,j,*_ in rec["known"]};edges={(i,j) for i,j,*_ in rec["active"]}
    need(edges<=known and len(edges)==len(rec["active"]) and len(known)==len(rec["known"]),"repeated or unsourced edge")
    d,e,paths=census(edges);rows=rec["rows"];f=rec["forms"]
    need({i for i,j in known}|{j for i,j in known}==set(range(len(f))) and
         len(set(map(digest,f)))==len(f) and
         set(map(int,rec["symbols"].get("D",{})))==d.keys() and
         set(map(int,rec["symbols"].get("E",{})))==e.keys(),"incorrect endpoints")
    for u in rec["symbols"].values():
        for t,k,n in u.values():need(V.size(V.T(t))==n,"term size")
    missing={(i,j) for i in d for j in e}-known
    need(len(rows)==len(missing) and [(z[0],z[1]) for z in rows]==sorted(missing)
         and digest([z[:4] for z in rows])==rec["candidate_digest"],"incomplete or changed forecast")
    need(len(rec["tools"])==len(rec["input_order"]) and set(rec["input_order"])==set(range(len(rec["tools"]))),"ground scope")
    correct=Counter()
    for i,j,n,w,status,z in rows:
        v=paths[i,j]
        need(len(v)==n and (list(min(v)) if v else None)==w and status in STATUSES,"wrong rectangle evidence")
        if status=="DIFFERENT":
            a,b,c=z
            need(a in rec["input_order"] and rec["tools"][a]==b and b!=c and len(c)==64,"bad distinction")
        elif status=="IDENTITY":
            label,q=z
            need(label in {"PROPER","CENSORED","NO_CONCRETE_DIFFERENCE"},"wrong reverse classification")
            if label=="PROPER":
                ix,x,y=q
                need(ix in rec["input_order"] and rec["tools"][ix]==x and x!=y and len(y)==64,"incorrect reverse")
            else:need(q is None,"unexpected witness")
        elif status=="CENSORED":need(z is None,"unknown with witness")
        else:need(isinstance(z,str) and len(z)==64,"symbol missing")
        correct[status]+=1
    need(dict(correct)==rec["truth"],"wrong truth totals")


def cell(rows):
    n=len(rows);k=sum(r[4]=="IDENTITY" for r in rows);u=sum(r[4] in UNCERTAIN for r in rows)
    return (n,k,u)


def summaries(rows,strata):
    buckets=defaultdict(lambda:[[],[]]);full=[[],[]]
    for r in rows:
        a=int(r[2]>0)
        buckets[strata(r[0],r[1])][a].append(r);full[a].append(r)
    low=high=Fraction(0);mass=0;units=[];obs=Counter()
    for u in sorted(buckets):
        b,a=map(cell,buckets[u]);n,k,h=a;m,l,t=b;z=min(m,n)
        if not z:continue
        units.append([u,a,b,z]);mass+=z
        low+=z*(Fraction(k,n)-Fraction(l+t,m));high+=z*(Fraction(k+h,n)-Fraction(l,m))
        obs.update(motif=n,control=m,motif_true=k,control_true=l,motif_unknown=h,control_unknown=t)
    return {"all_motif":cell(full[1]),"all_control":cell(full[0]),"common":dict(obs),
            "cells":len(units),"weight":mass,"units_digest":digest(units),
            "lower":str(low/mass) if mass else None,"upper":str(high/mass) if mass else None,
            "advantage_bounds":[float(low/mass),float(high/mass)] if mass else None,
            "positive":bool(mass and low>0)}


def score(rec):
    d,e,_=census({(u,v) for u,v,*_ in rec["active"]});terms=rec["symbols"]
    views={"all":lambda i,j:0, "within_D":lambda i,j:i,
           "D_and_E_degree":lambda i,j:(i,len(e[j])),
           "E_and_D_degree":lambda i,j:(j,len(d[i])),
           "D_degree_size":lambda i,j:(i,len(e[j]),terms["E"][str(j)][2])}
    z={t:summaries(rec["rows"],joint) for t,joint in views.items()}
    z["H1"]=not rec["unknown_factors"] and z["D_and_E_degree"]["positive"]
    return z
