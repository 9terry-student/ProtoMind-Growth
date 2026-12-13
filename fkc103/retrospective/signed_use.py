"""Post-run diagnostics only: frozen measurements, no learner import, new observation or vote."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from io import BytesIO
from zipfile import ZipFile
import sys,json,gzip
from ..source import ROOT,schedule
from ..pack import card,restore,canon
from ..conditional_audit import score_groups,feature_rows
from fkc047.observe import digest

def held_menu(seed,fit,key,observed,features):
    case=next(x for x in fit["cases"] if x["key"]==key)
    c=case["models"][0]
    group=tuple(x[0] for x in c["hits"])
    labels={x:int(a==b) for x,a,b,*_ in case["observed"]}
    omit={x:set(left+right) for x,_,_,left,right,_ in case["observed"]}
    ordered=[]
    for addr,cells in features.items():
        if tuple(x for x in sorted(labels) if x in cells and cells[x][0] not in omit[x])!=group:continue
        dist=Counter(cells[x][1] for x in group)
        if len(dist)<2:continue
        for v,n in dist.items():
            if n<2:continue
            counts=[[0,0],[0,0]]
            for x in group:counts[int(cells[x][1]==v)][labels[x]]+=1
            bits=[int(a<b) if a!=b else c["baseline"] for a,b in counts]
            gain=sum(max(y)for y in counts)-max(c["support"])
            tie=sha256(f"predicate/{seed}/{key}/{addr}/{v}".encode("ascii")).hexdigest()
            ordered.append((tie,[addr,v,counts,bits,gain]))
    pool=[x for _,x in sorted(ordered)]
    assert len(pool)==c["choices"] and digest(pool)==c["ordered"]
    assert pool[0]==c["B"] and max(pool,key=lambda x:x[4])==c["E"]
    return c,pool

def consult(model,feature,v):
    addr,val,_,sign,_=model
    probe=feature.get(addr,{}).get(v["argument"])
    d=v["plan"]
    if not probe or probe[0]>=v["cutoff"] or any(probe[0] in d[k]for k in ("binding","operands","opposite","execution")):return None
    return sign[int(probe[1]==val)]

def discrimination(seed,fit,features,common,all_features,expected):
    rows=[]
    for key in sorted({v["key"]for v in common}):
        c,pool=held_menu(seed,fit,key,common,features)
        test=[v for v in common if v["key"]==key]
        bits=[v["actual"] for v in test]
        base=sum(x==c["baseline"]for x in bits)
        ok=Counter();corrects=Counter()
        for i,m in enumerate(pool):
            guesses=[consult(m,all_features,v)for v in test]
            if m==c["E"]:assert guesses==[x["E"]for x in test]
            if m==c["B"]:assert guesses==[x["B"]for x in test]
            if None in guesses:continue
            score=sum(a==b for a,b in zip(bits,guesses,strict=True))
            corrects[score]+=1;ok["eligible"]+=1
            success=score>base and {a for a,b in zip(bits,guesses,strict=True) if a==b}=={0,1}
            ok["successful"]+=success
            ok["tied_best_gain"]+=m[4]==c["E"][4]
            ok["successful_best_gain"]+=success and m[4]==c["E"][4]
            if m==c["E"]:ok["chosen_success"]+=success
            if m==c["B"]:ok["blind_success"]+=success
        assert ok["eligible"]>=1 and ok["chosen_success"]==next(z["discriminates"]for z in expected if z["key"]==key)
        rows.append(dict(key=key,observations=[v["row"]for v in test],bits=bits,diverse=len(set(bits))==2,
                         training=c["support"],choices=len(pool),base_hits=base,distribution=dict(corrects),**ok))
    return rows

def influence(seed,second,features,common,later,all_features):
    output=[]
    idx={k["key"]:k for k in second["cases"]}
    for v in common:
        key=v["key"];x=v["argument"]
        row=dict(origin=v["row"],period=v["t"],key=key,x=x,earlier_correct=v["E"]==v["actual"],
                 in_pool=False,selected_example=False,later_reviews=[])
        output.append(row)
        if key not in idx:continue
        case=idx[key];db={z[0]:z for z in case["observed"]}
        assert x in db and v["row"]in db[x][3]+db[x][4]
        row["in_pool"]=True
        g=case["models"][0]
        groups=score_groups(seed,key,db,features)
        assert groups[0]==g and digest(groups)==case["pool"]
        if x not in [r[0]for r in g["hits"]]:continue
        row["selected_example"]=True
        row["fitted"]=g["E"];row["uniform"]=len(set(g["E"][3]))==1
        reduced=score_groups(seed,key,{k:a for k,a in db.items()if k!=x},features)
        reduced_model=reduced[0]["E"] if reduced else None
        row["reduced"]=reduced_model
        for z in later:
            if z["key"]!=key:continue
            assert z["argument"]not in db and z["row"]>v["row"]
            y=consult(g["E"],all_features,z)
            assert z["E"]==y
            alt=consult(reduced_model,all_features,z) if reduced_model else None
            effect=("UNAVAILABLE" if alt is None else "SAME" if alt==y else "HELP" if y==z["actual"] else "HURT")
            row["later_reviews"].append(dict(row=z["row"],argument=z["argument"],physical=z["root"],
                             observed=z["actual"],actual_model=y,without_one=alt,effect=effect))
    return output

def comparison(block):
    n=len(block);yes=sum(v['actual'] for v in block)
    return dict(n=n,agreement=yes,always_deny=n-yes,**{m:sum(v[m]==v['actual'] for v in block)for m in ("E","B","base")})

def secondary_use(cut,fit0,fit1,strict,alltests,cp):
    acquired=Counter();table={}
    # Only the measurements made before the second scheduled fit can alter it.
    early={u["row"]:u for u in strict if u["cut"]==cut}
    after=[u for u in alltests if u["cut"]>cut]
    terms={u["key"]for u in after}
    via=Counter()
    for h in fit1["cases"]:
        observed={x[0]:x for x in h["observed"]}
        for x,r,w in h["models"][0]["hits"]:
            a=observed[x]
            for place,rows in (("observation",set(a[3]+a[4])),("E-context",{r}),("B-context",{w})):
                for i in rows & early.keys():
                    prior=early[i]
                    table.setdefault(i,[]).append([place,h["key"],x])
                    via[place]+=1
                    via["other_question"]+=int(h["key"]!=prior["key"])
                    via["tested_question"]+=int(h["key"]in terms)
    direct=[]
    for u in strict:
        i=u["row"]
        for v in alltests:
            if v["t"]<=u["t"]:continue
            role=[k for k in ("binding","operands","execution","opposite") if i in v["plan"][k]]
            role.extend(k for k in ("E","B") if i==v["plan"][k][0])
            if role:
                assert i<v["cutoff"]
                direct.append(dict(origin=i,target=v["row"],source_key=u["key"],target_key=v["key"],roles=role,
                                   later_scheduled_fit=u["cut"]!=v["cut"],strict_target=v["strict"]))
    for v in strict:
        acquired["new_at_slate"]+=v["new_id"]
        acquired["new_at_call"]+=int(v["new_id"] and all(w!=v["answer"] for _,_,w in cp["app_cache"][v["cutoff"]:v["row"]]))
    keys=[{x["key"] for x in fit["cases"]}for fit in (fit0,fit1)]
    return dict(fits=[dict(cut=f["cut"],counts=f["counts"],
                           new_causes=sum(x["cause"][0]>cut for x in f["cases"]),
                           newest_cause=max((x["cause"][0] for x in f["cases"]),default=None))for f in (fit0,fit1)],
                newly_modelled=sorted(keys[1]-keys[0]),lost=sorted(keys[0]-keys[1]),
                evidence_roles=table,role_counts=dict(via),later_assignments=direct,answer_counts=dict(acquired))

def inspect_one(s):
    tic=process_time();wall=perf_counter()
    cohort="confirmatory";plan=schedule(cohort);assert s in plan["seeds"]
    folder=ROOT/"results"
    report=json.loads((folder/"confirmatory_verification.json").read_bytes())
    assert report["complete"] and report["status"]=="PASSED"
    report=next(x for x in report["lineages"]if x["seed"]==s)
    a=report["binding"]
    content=(folder/a["name"]).read_bytes()
    expected={k:a[k] for k in ("sha256","bytes")}
    body=restore(content,expected,"raw",cohort,s,("E","B","W"))
    assert card(body)==a["logical_zip"]
    with ZipFile(BytesIO(body))as z:
        name=f"{s}/E.json.gz";piece=z.read(name)
        assert sha256(piece).hexdigest()==a["members"][name]
        cp=json.loads(gzip.decompress(piece))["state"]
    del content,body,piece
    source=report["outcome"]["details"]["E"]
    b=plan["boundary"]
    pages={g["period"]:g for g in cp["inquiry"]["pages"]}
    first=pages[b+1]["search"]["conditional"]["review"]
    second=pages[b+5]["search"]["conditional"]["review"]
    def features(cut):
        return feature_rows({(u,v):(i,z)for i,(u,v,z)in enumerate(cp["app_cache"][:cut])if z is not None},cp["online_theory"]["teids"])
    future=features(len(cp["app_cache"]))
    alltests=[]
    for z in source["observed"]:
        page=pages[z["t"]];q=page["plans"][z["j"]];d=q["conditional"]
        assert q["proposal"]==z["key"] and d["value"]==z["argument"] and d["E"][-1]==z["E"]
        alltests.append(dict(z,cutoff=page["rows_before"],plan=d))
    strict=[v for v in alltests if v["strict"]]
    common=[v for v in strict if v["cut"]==b];later=[v for v in strict if v["cut"]>b]
    disc=discrimination(s,first,features(first["rows"]),common,future,source["common"]["questions"])
    inf=influence(s,second,features(second["rows"]),common,later,future)
    pivots=[x for x in source["review"]if x["pivotal"]]
    changed={x["origin"]:x for x in inf if x["selected_example"]}
    assert all(y["origin"] in changed and changed[y["origin"]]["fitted"]==y["post_condition"] for y in pivots)
    return dict(seed=s,source=expected["sha256"],common=comparison(common),later=comparison(later),
                unscreened=comparison([v for v in alltests if v["cut"]==b]),fixed_domain=disc,
                secondary=secondary_use(b,first,second,strict,alltests,cp),
                training_influence=inf,pivotal_origins=[x["origin"] for x in pivots],
                cost=dict(analysis_cpu_s=process_time()-tic,analysis_wall_s=perf_counter()-wall,
                          observed_peak_kib=getrusage(RUSAGE_SELF).ru_maxrss))

if __name__=="__main__":
    import resource
    resource.setrlimit(resource.RLIMIT_AS,(1000*1024**2,)*2)
    resource.setrlimit(resource.RLIMIT_CPU,(180,182))
    s=int(sys.argv[1]);out=inspect_one(s)
    path=ROOT/"retrospective"/f"{s}.json"
    with path.open("xb") as handle:handle.write(canon(out))
    print(s,out["common"],out["cost"],flush=True)
