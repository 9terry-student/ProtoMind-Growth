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
FORECAST=("H","C",*SIMPLE,"first","second")

def digest(entry):return sha256(canon(entry)[:-1]).hexdigest()

def inspect(doc,m,p,seed,origin):
    cp=doc["state"];b=p["boundary"];t=doc["end"]
    assert t==(p["midpoint"]if m=="M"else p["periods"]) and doc["arm"]==m
    assert not doc["restores"] and doc["trajectory"]==cp["inquiry"]["header"]["mode"]=="U"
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

def contacts(doc,page,issued):
    tr=page["trials"];plans=page["plans"];rows=doc["state"]["app_cache"]
    t=page["period"];out={};step=t%4
    z=page["search"]["commission"];manifest=z["orders"]
    assert z["opening"]==digest(issued)
    lookup={(a,b):j for j,(a,b,y)in enumerate(rows)}
    key="probe"if step in (1,2)else "test"
    used=[q for q in plans if key in q]
    assert len(used)==z["used"]
    assert used==[q for q in manifest if lookup.get(tuple(q["pair"]),page["rows_before"])>=page["rows_before"]]
    if used:assert used==plans
    for q in manifest:
        u=q[key];i=u["index"];item=issued["selected"][i]
        assert u["link"]==digest(item)
        role=u["role"]if key=="probe"else"A"
        v=item["target"]if role=="A"else item["probes"][role]
        assert q["pair"]==v["pair"] and q["actions"]==v["actions"]
        assert (i,role)not in out and 0<len(v["actions"])<=9
        r=out[i,role]=dict(period=t,pair=q["pair"],actions=q["actions"],
                            link=u["link"],commitment=page["commitment"])
        if role=="A":
            assert {k:z for k,z in q.items()if k!="test"}==v
            r.update(witness=u["witness"],forecast=u["forecast"])
        else:assert item["step"]==step
        if q not in used:
            r["status"]="PREEMPTED_BEFORE_DISPATCH";continue
        j=plans.index(q);trial=tr[j];s=trial["status"]
        r.update(status=s,slot=j)
        if (s not in SIGNED if role=="A"else s!="PROBE_OBSERVATION"):continue
        v=trial["answer"];at=lookup[tuple(q["pair"])]
        assert page["rows_before"]<=trial["before"]<=at<trial["after"]<=doc["periods"][str(t)][1]
        assert len(trial["sampled"])==len(q["actions"])
        assert rows[at]==[*q["pair"],v] and type(v)is int
        if role=="A":
            assert (v==q["prediction"])==bool(SIGNED[s])
            assert trial["exact"]=={a:y==v if y is not None else None for a,y in r["forecast"].items()}
        fb=[f for f in doc["feedback"].get(str(t),[])if [f["fi"],f["ai"]]==q["pair"]]
        assert len(fb)<=1 and all(x["resolved_eid"]==v for x in fb)
        r.update(y=v,row=at,feedback=fb,
                 fresh=v>=page["bank_before"] and doc["state"]["id_pair"][v]==q["pair"])
    return out

def read_events(doc,p):
    cp=doc["state"];rows=cp["app_cache"];index={(a,b):j for j,(a,b,y)in enumerate(rows)}
    assert len(index)==len(rows)
    pages=cp["inquiry"]["pages"]
    previous=cp["inquiry"]["prior"]["pages"][-4]["search"]["response"]["survey"]
    history=[];surveys=[];arm=cp["actions"][2:]
    for j in (0,4):
        first=pages[j];block=first["search"]["commission"]["survey"]
        cut=p["boundary"]+j
        assert first["period"]==cut+1 and block["cut"]==cut==previous["cut"]+4
        assert block["previous"]==digest(previous)
        earlier={m["key"]:m for m in previous["models"]}
        u=first["search"]["instrument"]["review"]
        assert block["review"]==digest(u)and u["cut"]==cut
        limit=first["rows_before"]
        assert u["rows"]==limit and u["bank"]==first["bank_before"]
        now={m["key"]:m for m in block["models"]}
        for m in now.values():verify_model(u,m,rows,limit)
        assert len(block["selected"])==block["counts"]["issued"]<=4
        seen=set();keys=set();records={}
        for page in pages[j:j+3]:
            contact=contacts(doc,page,block)
            assert not records.keys()&contact.keys()
            records.update(contact)
        assert len(records)==3*len(block["selected"])
        for i,q in enumerate(block["selected"]):
            assert q["index"]==i and q["step"]==1+i//2 and sorted(q["sequence"])==["C","H"]
            k=q["key"];x=q["x"];m=now[k];prev=earlier[k]
            assert k not in keys;keys.add(k)
            assert q["model"]==digest(m)and q["source"]==digest(prev)
            assert q["cut"]==cut and q["recent"]==any(a==k and yes for a,_,_,_,_,yes in block["intake"])
            case=u["cases"][m["question"]];target=q["target"];inf=target["conditional"];s=m["side"]
            assert prev["side"]==s==target["side"] and target["proposal"]==k
            assert x not in {f[0]for f in case["observed"]} and x==inf["value"]
            assert all(0<=z<limit for z in inf["binding"]+inf["execution"]+inf["operands"]+inf["opposite"])
            assert q["simple"]==dict(prior=target["prediction"],identity=x,
                  mode=m["constant"],last=m["recent"],mistakes=m["failed_mode"])
            assert prev["exact"]>prev["blind"]and m["exact"]>m["blind"]
            assert len(q["probes"]["H"]["actions"])==len(q["probes"]["C"]["actions"])
            for r in ("H","C","A"):
                pair=tuple(records[i,r]["pair"])
                assert pair not in seen and index.get(pair,limit)>=limit
                seen.add(pair)
                if r=="A":continue
                assert m[r]["address"]==prev[r]["address"]
                h,d=divmod(m[r]["address"],2)
                assert pair==((x,h)if d else(h,x))
                assert all(0<=z<limit for z in q["probes"][r]["receipts"])
            a=records[i,"A"];assert a["period"]==cut+3
            forecast=dict(q["simple"])
            source=[]
            for r in ("H","C"):
                h=records[i,r]
                assert h["period"]==cut+q["step"]<a["period"]
                expected=[h["period"],h["slot"],h["y"]]if "y"in h else None
                assert a["witness"][r]==expected
                if expected:assert h["row"]<pages[j+2]["rows_before"]
                forecast[r]=h.get("y")
                source.append(h)
            forecast.update(first=forecast[q["sequence"][0]],second=forecast[q["sequence"][1]])
            assert forecast==a["forecast"]
            full=all("y"in e for e in (a,*source))
            split=full and forecast["H"]!=forecast["C"]
            e=dict(cut=cut,index=i,key=k,side=s,x=x,sequence=q["sequence"],
                   carried_input=q["recent"],role_pin=q["model"],prior_pin=q["source"],
                   prior_scores=[prev["exact"],prev["blind"],len(prev["domain"])],
                   support=m["support"],signs=m["signs"],sign_score=m["correct_sign"],
                   scores=[m["exact"],m["blind"],len(m["domain"])],
                   expressions={r:m[r]for r in ("H","C")},
                   complete=full,split=split,H=source[0],C=source[1],A=a,ordered=q["order"],
                   binding=target["assignment"],target_receipts=inf)
            if full:
                e["correct"]={key:x0==a["y"]for key,x0 in forecast.items()}
                assert not any(h["fresh"]and h["y"]<first["bank_before"]for h in source)
            history.append(e)
        if j:
            for q in history:
                if q["cut"]!=p["boundary"]or "y"not in q["A"]:continue
                z=q["A"]
                member=next(v for v in block["intake"]if v[:5]==[q["key"],q["x"],z["row"],z["period"],z["slot"]])
                m=now.get(q["key"])
                match=bool(m and any(t[0]==q["x"]and t[3][-1]==z["row"]and t[1]==z["y"]for t in m["support"]))
                assert member[-1]==match
                q["next"]={"intake":match,"retained":bool(m and m["H"]["address"]==q["expressions"]["H"]["address"])}
        surveys.append(dict(cut=cut,counts=block["counts"],models=len(now),opening=digest(block),
             prior=digest(previous),intake=block["intake"],transitions=dict(Counter(q[-1]for q in block["changes"]))))
        previous=block
    return history,surveys

def score(events):
    t=Counter()
    for e in events:
        t["orders"]+=1
        t["prior_contact"]+=int(e["carried_input"])
        for role in ("H","C","A"):
            v=e[role];t[role+"_"+v["status"]]+=1
            if "y"not in v:continue
            t[role+"_measured"]+=1
            t[role+"_new"]+=int(v["fresh"])
            t[role+"_online"]+=int(bool(v["feedback"]))
        if "next"in e:
            t["first_measured"]+=1
            t["intake"]+=int(e["next"]["intake"])
        if not e["complete"]:continue
        t["complete"]+=1
        correct=e["correct"]
        for r in FORECAST:t["all_"+r]+=int(correct[r])
        if not e["split"]:
            t["common_hit"]+=int(correct["H"]);continue
        t["split"]+=1
        t["neither"]+=int(not(correct["H"]or correct["C"]))
        for r in FORECAST:t["hit_"+r]+=int(correct[r])
        for r in ("H","C"):
            if not correct[r]:continue
            if not any(correct[z]for z in SIMPLE):t["extra_"+r]+=1
            if e[r]["fresh"]:
                t["created_"+r]+=1
                if not e[r]["feedback"]and not e["A"]["feedback"]:t["direct_"+r]+=1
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
            assert m=="U"and z["prior_checkpoint"]==mid and initial==z["begin"]and s["config"]["periods"]==r
            assert all(z["ticks"][k]==stamps[k]for k in stamps)and z["periods"][str(limit+1)][::2]==sizes
            assert digest(s["inquiry"]["pages"][3])==cuts["M"]["notebook_head"]
            assert digest(s["app_cache"][:sizes[0]])==prefix[0]and digest(s["id_key"][:sizes[1]])==prefix[1]
    events,surveys=read_events(z,p)
    counts=score(events)
    first=z["periods"][str(p["boundary"]+1)]
    resource_used=dict(z["resource"],reviews=len(z["ticks"]),restores=0,physical_rows=len(s["app_cache"])-first[0],
            bank_growth=len(s["id_key"])-first[2],proposed=sum(len(q["plans"])for q in s["inquiry"]["pages"]))
    out=dict(cohort=c,seed=seed,history105=p["history105"][str(seed)],status="ORIGINAL_LOG_CHECKED",
             reproduced=False,trajectory="U",binding=raw,terminal=cuts,source=origin,steps=z["periods"],
             surveys=surveys,events=events,counts=counts,resource=resource_used,midpoint_cumulative=times,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
