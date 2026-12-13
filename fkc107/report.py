"""Original log arithmetic. No operational execution, retraining or alternative measures."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json,gzip,gc,time,sys,resource
from .pack import canon,card
from .source import ARMS,plan_for,input_info
from .capacity import check
from .retention import HOME
from .archive import put_atomic

SIGNED={"TEST_AGREEMENT":1,"TEST_COUNTEREXAMPLE":0}
SIMPLE=("mode","last","mistakes","prior","identity")
FORECAST=("H","C",*SIMPLE)

def digest(entry):return sha256(canon(entry)[:-1]).hexdigest()

def inspect(doc,m,p,seed,origin):
    cp=doc["state"];b=p["boundary"];t=doc["end"]
    assert t==(p["midpoint"]if m=="M"else p["periods"]) and doc["arm"]==m
    assert not doc["restores"] and doc["trajectory"]==cp["inquiry"]["header"]["mode"]=="V"
    assert doc["seed"]==cp["config"]["seed"]==seed and cp["completed_periods"]==t
    assert cp["config"]["periods"]==p["periods"] and len(cp["actions"]) in (38,39)
    assert doc["original"]==origin["state_digest"]==cp["inquiry"]["header"]["anchor"]
    assert cp["inquiry"]["prior"]["tip"]==origin["notebook_head"]
    f=cp["joint_review"];pages=cp["inquiry"]["pages"]
    assert cp["inquiry"]["state"]==f["seal"]
    by_cut={u["period"]:u for u in f["pages"]}
    assert len(by_cut)==len(f["pages"]) and digest(by_cut[b])==origin["formation_head"]
    assert [q["period"]for q in f["pages"]if q["period"]>b]==list(range(b+4,t+1,4))
    assert sorted(map(int,doc["ticks"]))==list(range(b+4,t+1,4))
    assert [q["period"]for q in pages]==list(range(b+1,t+1))
    stamp=digest(cp["inquiry"]["header"])
    for z in pages:
        j=z["period"]
        lo,hi,n,r=doc["periods"][str(j)]
        if j>b+1:assert doc["periods"][str(j-1)][1::2]==[lo,n]
        assert z["previous"]==stamp and z["rows_before"]==lo<=hi and z["bank_before"]==n<=r
        assert z["commitment"]==digest({k:v for k,v in z.items()if k not in ("commitment","trials")})
        assert len(z["plans"])==len(z["trials"])<=4
        assert [q["slot"]for q in z["trials"]]==list(range(len(z["trials"])))
        stamp=digest(z)
        if j%4==0:
            review=by_cut[j]
            assert digest(review)==doc["ticks"][str(j)]["joint"]==doc["pairing"][str(j)]
            assert len(review["assessment"])<=96
    assert stamp==cp["inquiry"]["tip"]
    assert len(cp["id_key"])==r and len(cp["app_cache"])==hi
    assert doc["ticks"][str(t)]["full"]==doc["latest"]
    assert doc["ticks"][str(t)]["joint"]==f["tip"]
    return dict(seed=seed,period=t,state_digest=doc["latest"],formation_head=f["tip"],notebook_head=stamp)

def verify_model(u,m,rows,limit):
    src=u["cases"][m["question"]]
    assert m["key"]==src["key"] and m["side"]in (0,1)
    s=m["side"];past={z[0]:z for z in src["observed"]if z[-1] is None}
    forbidden={i for z in past.values()for i in z[3]+z[4]}
    assert len(m["support"])==len(m["domain"])>=3 and m["domain"]==sorted(set(m["domain"]))
    assert len(m["pool"])>=2 and m["C"]["address"]==m["pool"][0][0]
    score=Counter()
    flags=[]
    for v,x,bit in zip(m["support"],m["domain"],m["signs"],strict=True):
        z=past[x]
        assert v[:5]==[x,z[1+s],z[2-s],z[3+s],z[4-s]]
        _,y,alt,ta,tb,rh,h,rc,c=v
        assert all(0<=i<limit for i in ta+tb+[rh,rc])
        assert ta and rows[ta[-1]][2]==y
        if tb:assert rows[tb[-1]][2]==alt
        assert rh not in forbidden and rc not in forbidden
        assert int(h==alt)==bit==int(c==alt)
        flags.append(y==alt)
        for mode,i,k in (("H",rh,h),("C",rc,c)):
            f=m[mode];head,d=divmod(f["address"],2)
            assert f["head"]==head and f["order"]==d
            assert rows[i]==([x,head,k]if d else [head,x,k])
            score[mode]+=k==y
    assert len(set(flags))==2 and sum(a==b for a,b in zip(flags,m["signs"],strict=True))==m["correct_sign"]
    assert m["exact"]==score["H"]==max(t for _,t in m["pool"])>=m["blind"]==score["C"]==m["pool"][0][1]
    assert next(k for k,t in m["pool"]if t==m["exact"])==m["H"]["address"]
    return src

def read_events(doc,p):
    cp=doc["state"];rows=cp["app_cache"];index={(a,b):j for j,(a,b,y)in enumerate(rows)}
    assert len(index)==len(rows)
    pages=cp["inquiry"]["pages"]
    records=[];summaries=[];left=None;epochs=[]
    for z in pages:
        t=z["period"];i=t%4
        if i not in (1,2):continue
        work=z["search"]["response"]
        if i==1:
            u=z["search"]["instrument"]["review"];survey=work["survey"]
            cut=t-1;length=survey["counts"];endpoint=u["rows"]
            assert survey["review"]==digest(u) and u["cut"]==survey["cut"]==cut
            assert survey["earlier"]==(digest(left)if left is not None else None)
            assert endpoint==z["rows_before"] and u["bank"]==z["bank_before"]
            models={digest(m):m for m in survey["models"]}
            assert len(models)==len(survey["models"])==length.get("family",0)
            cases={d:verify_model(u,m,rows,endpoint)for d,m in models.items()}
            reserved=set()
            for cfg in survey["orders"]:
                assert len(cfg)<=4 and len({q["proposal"]for q in cfg})==len(cfg)
                for q in cfg:
                    key=tuple(q["pair"])
                    assert key not in reserved and index.get(key,endpoint)>=endpoint
                    reserved.add(key)
            assert len(reserved)==length["selected"]
            left=survey
            by_case={m["key"]:m for m in models.values()}
            epochs.append((by_case,{k["key"]:k for k in u["cases"]}))
            summaries.append(dict(cut=cut,counts=length,inquiry_cases=survey["cases"],
                     menu=survey["ordered"],epoch=work["source"],ordinary=u["counts"],
                     transitions=dict(Counter(j["action"]for j in survey["assessment"]))))
        assert work["source"]==digest(survey)
        orders=survey["orders"][i-1];assert work["reserved"]==len(orders)
        actual=[k for k in z["plans"]if "response"in k]
        assert actual==[q for q in orders if index.get(tuple(q["pair"]),z["rows_before"])>=z["rows_before"]]
        assert work["used"]==len(actual)
        if actual:assert actual==z["plans"]
        for q in orders:
            u0=q["response"];key=u0["family"];m=models[key];case=cases[key];cond=q["conditional"]
            x=cond["value"];ref=q["prediction"];pair=q["pair"];ob=u0["forecast"]
            assert set(ob)==set(FORECAST)and all(type(j)is int and 0<=j<u["bank"]for j in ob.values())
            assert ref==ob["prior"]and x==ob["identity"]and ref not in (ob["H"],ob["C"])
            assert ob["mode"]==m["constant"]and ob["last"]==m["recent"]and ob["mistakes"]==m["failed_mode"]
            assert u0["split"]==(ob["H"]!=ob["C"])and cond["cut"]==cut
            assert q["side"]==m["side"] and q["proposal"]==m["key"] and x not in {r[0]for r in case["observed"]}
            assert len(q["actions"])<=9 and all(0<=j<=len(cp["actions"])for j in q["actions"])
            used=cond["opposite"]+cond["binding"]+cond["operands"]+cond["execution"]
            assert all(0<=j<endpoint for j in used)
            witnesses=[]
            for tag in ("H","C"):
                r=u0["row_"+tag];head,sw=divmod(m[tag]["address"],2)
                assert 0<=r<endpoint and r not in used
                assert rows[r]==([x,head,ob[tag]]if sw else [head,x,ob[tag]])
                witnesses.append(r)
            if u0["split"]:assert m["exact"]>m["blind"] and witnesses[0]!=witnesses[1]
            prior=[f[1+m["side"]]for f in case["observed"]]
            trial=dict(cut=cut,period=t,key=m["key"],x=x,pair=pair,side=m["side"],
                    forecast=ob,split=u0["split"],evidence=witnesses,other_rows=sorted(set(used)),
                    binding=q["assignment"],actions=q["actions"],commitment=z["commitment"],
                    order=u0["order"],rule={k:m[k]for k in ("H","C","domain","support","signs","exact","blind","correct_sign")},
                    population=len(m["pool"]),previous_answer_set=sorted(set(prior)))
            records.append(trial)
            if q not in actual:
                trial["status"]="PREEMPTED_BEFORE_DISPATCH"
                assert index[tuple(pair)]<z["rows_before"]
                continue
            i0=actual.index(q);e=z["trials"][i0];j=index.get(tuple(pair))
            trial.update(slot=i0,status=e["status"])
            if e["status"]not in SIGNED:continue
            y=e["answer"]
            assert type(y)is int and int(y==ref)==SIGNED[e["status"]]
            assert z["rows_before"]<=e["before"]<=j<e["after"]<=doc["periods"][str(t)][1]
            assert rows[j]==[*pair,y]and len(e["sampled"])==len(q["actions"])
            assert e["correct"]=={k:v==y for k,v in ob.items()}
            hits=[f["resolution_kind"]for f in doc["feedback"].get(str(t),[])
                        if [f["fi"],f["ai"]]==pair]
            assert len(hits)<=1
            trial.update(row=j,y=y,correct=e["correct"],feedback=hits,
                    unseen_answer_this_case=y not in prior,
                    fresh_creation=y>=z["bank_before"]and cp["id_pair"][y]==pair)
    assert len(epochs)==2
    by_case,observed=epochs[1]
    for h in records:
        if h["cut"]!=p["boundary"]or "y"not in h:continue
        k=h["key"];x=h["x"];m=by_case.get(k)
        d=dict(reconsidered=k in observed,refitted=False,matched_receipt=False)
        if k in observed:
            q=next((q for q in observed[k]["observed"]if q[0]==x),None)
            if q:
                assert q[1+h["side"]]==h["y"] and q[2-h["side"]]==h["forecast"]["prior"]
                d["matched_receipt"]=q[5]is None and h["row"]==q[3+h["side"]][-1]
        if m is not None:
            agreed=next((q for q in m["support"]if q[0]==x),None)
            assert m["side"]==h["side"]
            d.update(refitted=True,current=m["H"]["address"],changed=m["H"]["address"]!=h["rule"]["H"]["address"],
                     included=bool(agreed))
            if agreed:assert d["matched_receipt"] and agreed[1]==h["y"] and agreed[3][-1]==h["row"]
        h["next_review"]=d
    return records,summaries

def score(events):
    t=Counter();success=defaultdict(set);reused=set()
    for v in events:
        t["commitments"]+=1;t["status_"+v["status"]]+=1
        if v["split"]:t["split_orders"]+=1
        if "y"not in v:continue
        t["answered"]+=1
        y=v["y"];hit=v["correct"];v0=v["forecast"]
        for m in FORECAST:t["all_"+m]+=int(hit[m])
        t["new_birth"]+=int(v["fresh_creation"])
        n=v.get("next_review",{})
        t["reconsidered"]+=int(n.get("matched_receipt",False))
        if n.get("included"):
            t["retrained"]+=1;reused.add(v["key"])
            t["retrained_changed"]+=int(n["changed"])
        if not v["split"]:continue
        t["split"]+=1
        assert not(hit["H"]and hit["C"])
        for m in FORECAST:t["test_"+m]+=int(hit[m])
        t["none"]+=int(not(hit["H"]or hit["C"]))
        t["masked"]+=int(bool(v["feedback"]))
        if not v["feedback"]:
            t["unmasked"]+=1
            for m in ("H","C"):t["unmasked_"+m]+=int(hit[m])
        for m in ("H","C"):
            if not hit[m]:continue
            if not any(hit[s]for s in SIMPLE):t["extra_"+m]+=1
            if not v["feedback"]and v["unseen_answer_this_case"]and not any(hit[s]for s in SIMPLE):
                t["specific_"+m]+=1
            if v["key"]in reused and not n:t["later_"+m]+=1
            success[(v["cut"],v["key"],m)].add(y)
    for k in ("H","C"):
        t["different_"+k]=sum(len(answers)>=2 for key,answers in success.items()if key[-1]==k)
    return dict(t)

def analyse(c,home,seed):
    start=time.process_time();wall=time.monotonic()
    p=plan_for(c);check(home)
    assert home.resolve()==HOME
    _,_,origin=input_info(p,seed)
    mask=home/(c+"-pack");raw=json.loads((mask/f"{seed}.json").read_bytes())
    assert raw["cohort"]==c and raw["seeds"]==[seed] and card((mask/raw["name"]).read_bytes())=={k:raw[k]for k in ("bytes","sha256")}
    loc=home/c/str(seed);cuts={}
    for m in ARMS:
        data=(loc/(m+".json.gz")).read_bytes();pin=card(data)
        assert json.loads((loc/(m+".seal")).read_bytes())==pin
        assert pin["sha256"]==raw["members"][f"{seed}/{m}.json.gz"]
        z=json.loads(gzip.decompress(data));del data
        cuts[m]=inspect(z,m,p,seed,origin);s=z["state"]
        if m=="M":
            assert z["prior_checkpoint"]is None
            mid=pin;initial=z["begin"]
            sizes=[len(s["app_cache"]),len(s["id_key"])]
            prefix=[digest(s["app_cache"]),digest(s["id_key"])]
            limit=z["end"];r=s["config"]["periods"]
            times=z["resource"];stamps=z["ticks"]
            del z,s
            gc.collect()
        else:
            assert m=="V"and z["prior_checkpoint"]==mid and initial==z["begin"]and s["config"]["periods"]==r
            assert all(z["ticks"][k]==stamps[k]for k in stamps)and z["periods"][str(limit+1)][::2]==sizes
            assert digest(s["inquiry"]["pages"][3])==cuts["M"]["notebook_head"]
            assert digest(s["app_cache"][:sizes[0]])==prefix[0]and digest(s["id_key"][:sizes[1]])==prefix[1]
    events,surveys=read_events(z,p)
    counts=score(events)
    first=z["periods"][str(p["boundary"]+1)]
    resource_used=dict(z["resource"],reviews=len(z["ticks"]),restores=0,physical_rows=len(s["app_cache"])-first[0],
            bank_growth=len(s["id_key"])-first[2],proposed=sum(len(q["plans"])for q in s["inquiry"]["pages"]))
    out=dict(cohort=c,seed=seed,history105=p["history105"][str(seed)],status="ORIGINAL_LOG_CHECKED",
             reproduced=False,trajectory="V",binding=raw,terminal=cuts,source=origin,steps=z["periods"],
             surveys=surveys,events=events,counts=counts,resource=resource_used,midpoint_cumulative=times,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
