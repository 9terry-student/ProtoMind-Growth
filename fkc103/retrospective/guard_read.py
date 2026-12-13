"""Evaluator-only feasibility, no claims of operational proof discovery."""
from collections import Counter
from pathlib import Path
from resource import setrlimit,RLIMIT_AS,RLIMIT_CPU,getrusage,RUSAGE_SELF
from io import BytesIO
from zipfile import ZipFile
from time import process_time,perf_counter
import json,gzip,sys
from hashlib import sha256
from functools import lru_cache
from fkc053 import lambda_check as L
from fkc076.retrospective.bounded_beta import Censored,Referee
from ..pack import card,restore,canon
from ..source import ROOT
from ..conditional_audit import feature_rows
from .signed_use import held_menu

def subst(term,key,value):
    if term==key:return value,1
    if term[0]in ("F","B"):return term,0
    a,n=subst(term[1],key,value)
    if term[0]=="L":return ("L",a),n
    b,m=subst(term[2],key,value)
    return ("A",a,b),n+m

def safely(t):
    v=Referee(150000).run(t)
    assert L.norm(t)==v
    return v

def bounded_one(s):
    start=process_time();w=perf_counter()
    cohort="confirmatory"
    j=json.loads((ROOT/"results/confirmatory_verification.json").read_bytes())
    assert j["complete"] and j["status"]=="PASSED"
    y=next(h for h in j["lineages"]if h["seed"]==s)
    card0=y["binding"]
    package=(ROOT/"results"/card0["name"]).read_bytes()
    b=restore(package,{k:card0[k]for k in ("bytes","sha256")},"raw",cohort,s,("E","B","W"))
    assert card(b)==card0["logical_zip"]
    with ZipFile(BytesIO(b))as z:
        name=f"{s}/E.json.gz";part=z.read(name)
        assert sha256(part).hexdigest()==card0["members"][name]
        cp=json.loads(gzip.decompress(part))["state"]
    del b,package,part
    @lru_cache(maxsize=10000)
    def val(i):
        if i<2:return (L.K,L.S)[i]
        m,n=cp["id_pair"][i]
        assert 0<=m<i and 0<=n<i
        return safely(("A",val(m),val(n)))
    ids=cp["online_theory"]["teids"]
    names=tuple(val(i)for i in ids)
    variable=("F",0)
    @lru_cache(maxsize=72)
    def context(j):
        h=names[j//2]
        return safely(("A",variable,h)if j%2 else ("A",h,variable))
    @lru_cache(maxsize=1000)
    def sides(k):return tuple(safely(L.lower(v,names)) for v in L.parse_eq(k))
    def implication(k,addr,y):
        a,b=sides(k);assert a!=b
        t=context(addr);v=val(y)
        x,n=subst(a,t,v);z,m=subst(b,t,v)
        if not n+m:return ("NO_OCCURRENCE",0)
        return ("JOIN"if safely(x)==safely(z)else "NO_JOIN",n+m)
    output=[]
    for page in cp["inquiry"]["pages"]:
        fit=page["search"]["conditional"].get("review")
        if fit is None:continue
        cut=fit["rows"]
        rows={(u,a):(i,r)for i,(u,a,r)in enumerate(cp["app_cache"][:cut])if r is not None}
        feat=feature_rows(rows,ids)
        counts=Counter();found=[]
        for case in fit["cases"]:
            k=case["key"]
            c,choices=held_menu(s,fit,k,None,feat)
            for model in choices:
                addr,y,hist,pred,_=model
                counts["context_total"]+=1
                if hist[1][0]!=0:continue
                assert hist[1][1]>=2 and pred[1]==1
                is_e=model==c["E"];is_b=model==c["B"]
                counts["locally_pure_positive"]+=1
                counts["locally_pure_positive_E"]+=is_e
                conflicts=[x for x,l,r,*_ in case["observed"] if l!=r and x in feat[addr] and feat[addr][x][1]==y]
                if conflicts:
                    counts["contradicted_elsewhere"]+=1;continue
                try:status,n=implication(k,addr,y)
                except (Censored,RecursionError):
                    status,n="UNKNOWN",None
                except AssertionError as e:
                    if str(e)!="independent lambda bound reached":raise
                    status,n="UNKNOWN",None
                counts[status]+=1
                if status=="JOIN":
                    labels=[[x,l,r,feat[addr][x][0]]for x,l,r,*_ in case["observed"]
                            if x in feat[addr] and feat[addr][x][1]==y]
                    assert len(labels)>=2 and all(l==r for x,l,r,_ in labels)
                    values=len(set(l for x,l,_,_ in labels))
                    found.append(dict(question=k,probe=addr,y=y,occurrences=n,selected_E=is_e,selected_B=is_b,
                                      values=values,support=len(labels),support_sha256=sha256(canon(labels)).hexdigest()))
        assert sum(counts[k]for k in ("NO_OCCURRENCE","NO_JOIN","JOIN","UNKNOWN","contradicted_elsewhere"))==counts["locally_pure_positive"]
        output.append(dict(cut=fit["cut"],counts=dict(counts),joins=found))
    return dict(seed=s,source=card0["sha256"],diagnostic=output,
                cost=dict(cpu_s=process_time()-start,wall_s=perf_counter()-w,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss))
if __name__=="__main__":
    setrlimit(RLIMIT_AS,(1000*1024**2,)*2)
    setrlimit(RLIMIT_CPU,(180,182))
    s=int(sys.argv[1]);out=bounded_one(s)
    with (ROOT/"retrospective"/f"guard-{s}.json").open("xb")as f:f.write(canon(out))
    print(s,[x["counts"]for x in out["diagnostic"]],out["cost"],flush=True)
