"""Optional aggregate structural diagnosis. No actor, proposals, targets or evaluator feedback.
Proves only a physical reachability obstruction in this particular finite state machine.
"""
from pathlib import Path
import argparse,resource,gzip,json
from hashlib import sha256
from time import perf_counter,process_time
from collections import Counter
from itertools import product
from fkc045 import verify as V
from fkc053.verify import need
from .source import ROOT,plan_for
from .archive import put_atomic

def witness_costs(ids,history):
    best={k:1 for k in ids}
    # Any closed expression of <=9 actions contains at most four binary nodes.
    for _ in range(4):
        d=best.copy()
        for f,x,y in history:
            if y is None or f not in best or x not in best:continue
            fee=1+best[f]+best[x]
            if fee<=9 and fee<d.get(y,10):d[y]=fee
        best=d
    return best

def bounds(state,pg):
    cut=pg["rows_before"];n=pg["bank_before"]
    rows=state["app_cache"][:cut]
    ids=state["actions"];names=ids[2:]
    conf=state["config"]
    need(conf["horizon"]==9 and len(ids)==38 and ids[:2]==[0,1]and
         names==state["online_theory"]["teids"]and len(conf["tool_add_schedule"])<=pg["period"]-1,
         "different action environment")
    tr={(f,x):v for f,x,v in rows}
    need(len(tr)==cut,"not a physical table")
    small=set(product(ids,repeat=2))
    holes=len(small-tr.keys())
    low=set(ids)|{tr[q]for q in small if tr.get(q)is not None}
    least=witness_costs(names,rows)
    require={x for x,h in least.items()if x not in low}
    need(all(least[v]>=5 for v in require),"incorrect direct lower bound")
    # If one-operation coverage is incomplete, report the gap but no theorem.
    closure=dict(named=len(ids),cost3_pairs=len(small),cost3_missing=holes,
                 cost3_null=sum(q in tr and tr[q]is None for q in small),
                 through3=len(low),bank=n,known_promoted_recipes=len(least),
                 outside_low_with_recipe=len(require),recipe_price=dict(Counter(least.values())))
    if holes:return dict(closure=closure,proved=False)
    census=pg["search"]["instrument"]["review"];counts=Counter()
    need(census["cut"]==pg["period"]-1 and census["bank"]==n and census["rows"]==cut,"stale cut")
    bucket={};unknown=set()
    def read(u,x):
        if V.is_var(u):return x
        if not V.is_app(u):return names[u]
        l=read(u[0],x)
        if l is None:return None
        r=read(u[1],x)
        if r is None:return None
        return tr.get((l,r))
    def add(category,pair,k,x):
        item=bucket.setdefault(category,[set(),set(),set(),set()])
        for s,y in zip(item,(pair,k,x,(k,x)),strict=True):s.add(y)
    for h in census["cases"]:
        counts["cases"]+=1
        k=h["key"];terms=V.parse_key(k);g,=h["models"]
        addr,cell,_,signs,_=g["E"]
        if signs[1]==signs[0]:continue
        counts["varying"]+=1
        prior={r[0] for r in h["observed"]}
        head=names[addr//2]
        for x in range(n):
            if x in prior:continue
            p=(x,head)if addr&1 else (head,x)
            context=tr.get(p)
            if context is None:continue
            counts["earlier_feature"]+=1
            a,b=[read(z,x)for z in terms]
            if (a is None)==(b is None):continue
            z=terms[int(b is None)]
            if not V.is_app(z):continue
            pair=tuple(read(v,x) for v in z)
            if None in pair or pair in tr:continue
            add("unknown_root",pair,k,x)
            if not all(v in least for v in pair):continue
            add("prior_recipes",pair,k,x)
            if 1+sum(least[v] for v in pair)<=9:
                add("direct_known",pair,k,x);continue
            if any(v in low for v in pair):continue
            unknown.add(pair)
            add("blocked",pair,k,x)
            if min(least[v]for v in pair)>7:continue
            add("split_eligible",pair,k,x)
            if x in names:add("split_named",pair,k,x)
            if x in least:add("split_known_input",pair,k,x)
            if signs[int(context==cell)]!=g["baseline"]:add("split_departure",pair,k,x)
    need(not any((l,r)in unknown for l,r,w in state["app_cache"][cut:]),"challenge to the lower-bound argument")
    return dict(closure=closure,proved=True,counts=dict(counts),
                funnel={k:dict(physical=len(z[0]),questions=len(z[1]),inputs=len(z[2]),bindings=len(z[3]))
                        for k,z in bucket.items()})

def evaluate(home,p,s):
    raw=home/p["cohort"]/str(s)/"A.json.gz"
    receipt=home/(p["cohort"]+"-reports")/(str(s)+".json")
    r=json.loads(receipt.read_bytes())
    need(r["status"]=="PASSED"and r["seed"]==s and r["cohort"]==p["cohort"],"no sealed endpoint")
    data=raw.read_bytes();h=sha256(data).hexdigest()
    need(h==r["binding"]["members"][str(s)+"/A.json.gz"],"wrong source")
    item=json.loads(gzip.decompress(data));cp=item["state"]
    need(item["latest"]==r["terminal"]["A"]["state_digest"] and item["arm"]=="A","wrong terminal")
    return dict(seed=s,member=h,cuts={str(pg["period"]-1):bounds(cp,pg)
                for pg in cp["inquiry"]["pages"] if pg["period"]%4==1})

def main(home,c):
    resource.setrlimit(resource.RLIMIT_AS,(1000*1024**2,)*2)
    resource.setrlimit(resource.RLIMIT_CPU,(180,180))
    tic=process_time();start=perf_counter();p=plan_for(c)
    report=dict(nonvoting=True,cohort=c,source="sealed A only",items=[evaluate(home,p,s)for s in p["seeds"]])
    report["cost"]=dict(cpu_s=process_time()-tic,wall_s=perf_counter()-start,
                        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    target=ROOT/"results"/(c+"_physical_diagnostic.json")
    put_atomic(target,(json.dumps(report,sort_keys=True)+"\n").encode())
    print(report["cost"],sha256(target.read_bytes()).hexdigest())
    for h in report["items"]:
        print(h["seed"],[{k:z["physical"]for k,z in r.get("funnel",{}).items()}for r in h["cuts"].values()])

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("home",type=Path);a.add_argument("cohort",choices=["pilot","confirmatory"])
    p=a.parse_args();main(p.home,p.cohort)
