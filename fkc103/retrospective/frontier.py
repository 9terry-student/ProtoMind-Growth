"""Descriptive sampling opportunity only. No application, intervention or replay."""
from collections import defaultdict,Counter
from functools import lru_cache
from resource import setrlimit,RLIMIT_AS,RLIMIT_CPU,getrusage,RUSAGE_SELF
from pathlib import Path
from time import process_time,perf_counter
from zipfile import ZipFile
from io import BytesIO
import sys,json,gzip
from hashlib import sha256
from ..source import ROOT
from ..pack import card,canon,restore
from fkc045 import verify as V

def cuts(cp,fit,pages):
    top=fit["rows"];truth=cp["app_cache"]
    alphabet=cp["online_theory"]["teids"]
    observed={(a,b):w for a,b,w in truth[:top]}
    # Minimum physical cost in pure action depth for already witnessed operands.
    by_length=[set(alphabet)]+[set()for _ in range(4)]
    costs={x:1 for x in alphabet}
    for layer in range(1,5):
        for (f,x),y in observed.items():
            if y is not None and y not in costs and costs.get(f,99)+costs.get(x,99)+1==2*layer+1:
                by_length[layer].add(y)
        costs.update(dict.fromkeys(by_length[layer],2*layer+1))
    def known(t,x):
        if type(t)is int:return alphabet[t]
        if t[0]=="V":return x
        return observed.get((known(t[0],x),known(t[1],x)))
    report=Counter();summary={};pairs=set();predicates=set()
    downstream={(a,b):[top+i,c]for i,(a,b,c) in enumerate(truth[top:])}
    index=defaultdict(set)
    natural=Counter();fans=defaultdict(set);sides=defaultdict(set);reverse=defaultdict(set)
    for case in fit["cases"]:
        key=case["key"];g=case["models"][0];target=g["E"]
        report["questions"]+=1
        if target[3][0]==target[3][1]:continue
        report["varying_predictions"]+=1
        h=target[0];fn=alphabet[h//2];terms=V.parse_key(key)
        labelled=set(v[0]for v in case["observed"])
        opt=Counter()
        for x,k in sorted(costs.items()):
            if k>7 or x in labelled:continue
            results=[known(q,x)for q in terms]
            if results.count(None)!=1:continue
            side=results.index(None);t=terms[side]
            if type(t)is int or t[0]=="V":continue
            root=tuple(known(u,x)for u in t)
            if root in observed or None in root:continue
            direct=1+sum(costs.get(v,10**6) for v in root)
            ctx=(x,fn) if h%2 else (fn,x)
            if root==ctx or ctx in observed:continue
            measure=k+2
            group="in_range"if direct<=9 else "beyond"
            opt[group]+=1
            if direct<=9:
                pairs.add(root);predicates.add(ctx)
                fans[ctx].add(root);sides[ctx].add(key);reverse[root].add(ctx)
                if measure<direct:
                    opt["cheaper"]+=1;index[key].add(x)
                    if root in downstream:
                        opt["natural_target"]+=1
                        if ctx in downstream and downstream[ctx][0]<downstream[root][0]:
                            opt["observed_in_order"]+=1
                    if ctx in downstream:opt["natural_feature"]+=1
                if g["E"][0]!=g["B"][0]:
                    opt["other_context"]+=1
        if opt:
            summary[key]=dict(opt);natural.update(opt)
    return dict(cut=fit["cut"],screen=dict(report),totals=dict(natural),distinct_target_roots=len(pairs),
                distinct_missing_contexts=len(predicates),literals_with_less_costly_probe=len(index),
                by_literal=summary,targets_per_probe=dict(Counter(map(len,fans.values()))),
                questions_per_probe=dict(Counter(map(len,sides.values()))),
                probes_per_target=dict(Counter(map(len,reverse.values()))),
                distinct_links=sum(map(len,fans.values())))

def inspect(s):
    tic=process_time();wall=perf_counter()
    cohort="confirmatory"
    j=json.loads((ROOT/"results/confirmatory_verification.json").read_bytes())
    assert j["complete"] and j["status"]=="PASSED"
    y=next(h for h in j["lineages"]if h["seed"]==s)
    a=y["binding"]
    package=(ROOT/"results"/a["name"]).read_bytes()
    b=restore(package,{k:a[k]for k in ("bytes","sha256")},"raw",cohort,s,("E","B","W"))
    assert card(b)==a["logical_zip"]
    with ZipFile(BytesIO(b))as z:
        name=f"{s}/E.json.gz";part=z.read(name)
        assert sha256(part).hexdigest()==a["members"][name]
        cp=json.loads(gzip.decompress(part))["state"]
    del b,package,part
    out=[]
    pages=cp["inquiry"]["pages"]
    for page in pages:
        f=page["search"]["conditional"].get("review")
        if f is not None:out.append(cuts(cp,f,pages))
    return dict(seed=s,source=a["sha256"],cuts=out,
                resource=dict(cpu_s=process_time()-tic,wall_s=perf_counter()-wall,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss))

if __name__=="__main__":
    setrlimit(RLIMIT_AS,(1000*1024**2,)*2)
    setrlimit(RLIMIT_CPU,(180,182))
    s=int(sys.argv[1]);doc=inspect(s)
    with (ROOT/"retrospective"/f"frontier-{s}.json").open("xb")as f:f.write(canon(doc))
    print(s,[{k:v for k,v in z.items()if k!="by_literal"}for z in doc["cuts"]],doc["resource"],flush=True)
