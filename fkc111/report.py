"""Arithmetic, identity, and chronology of sealed original trajectories only.
No policy call, refit, theorem proving, alternate execution or actor reconstruction.
"""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json,gzip,gc,time,sys,resource
from .pack import canon,card
from .source import ARMS,plan_for,input_info
from .capacity import check
from .retention import HOME
from .archive import put_atomic

def digest(entry):return sha256(canon(entry)[:-1]).hexdigest()
def inspect(doc,m,p,seed,origin):
    cp=doc["state"];b=p["boundary"];t=doc["end"]
    assert t==p["periods"] and doc["arm"]==m
    assert not doc["restores"] and cp["inquiry"]["header"]["mode"]==m
    assert doc["seed"]==cp["config"]["seed"]==seed and cp["completed_periods"]==t
    assert cp["config"]["periods"]==t and len(cp["actions"]) in (38,39)
    assert doc["original"]==origin["state_digest"]==cp["inquiry"]["header"]["anchor"]
    assert cp["inquiry"]["prior"]["tip"]==origin["notebook_head"]
    f=cp["joint_review"];pages=cp["inquiry"]["pages"]
    assert cp["inquiry"]["state"]==f["seal"]
    by_cut={u["period"]:u for u in f["pages"]}
    assert len(by_cut)==len(f["pages"]) and digest(by_cut[b])==origin["formation_head"]
    assert [q["period"]for q in f["pages"]if q["period"]>b]==p["blocks"]
    assert sorted(map(int,doc["ticks"]))==p["blocks"]==sorted(map(int,doc["snapshots"]))
    assert [q["period"]for q in pages]==list(range(b+1,t+1))
    stamp=digest(cp["inquiry"]["header"])
    logs=cp["period_logs"][-len(pages):]
    for z,rlog in zip(pages,logs,strict=True):
        j=z["period"];lo,hi,n,r=doc["periods"][str(j)]
        if j>b+1:assert doc["periods"][str(j-1)][1::2]==[lo,n]
        assert z["previous"]==stamp and z["rows_before"]==lo<=hi and z["bank_before"]==n<=r
        assert z["ordered_tasks"]==0 and rlog["period"]==j and rlog["bank_size_delta"]==r-n
        assert rlog["period_target_cap"]==j*p["allocs_per_period"]and not rlog["promoted_count_delta"]
        assert not rlog["dangling_or_cyclic_errors_cum"]
        stamp=digest(z)
        if j%4==0:
            tick=doc["ticks"][str(j)]
            assert digest(by_cut[j])==tick["joint"]and stamp==tick["notebook"]
            assert by_cut[j]["previous"]==digest(by_cut[j-4])
            assert len(by_cut[j]["assessment"])<=p["visits"] and z["review"]["period"]==j
            assert digest(doc["snapshots"][str(j)])==tick["snapshot"]
            assert (hi,r)==(tick["rows"],tick["bank"])
        else:assert "review"not in z
    assert stamp==cp["inquiry"]["tip"] and doc["ticks"][str(t)]["joint"]==f["tip"]
    assert len(cp["id_key"])==r and len(cp["app_cache"])==hi
    term=dict(seed=seed,period=t,state_digest=doc["latest"],formation_head=f["tip"],notebook_head=stamp)
    def total(k):return sum(i[k+"_delta"]for i in logs)
    arm=dict(doc["resource"],reviews=len(p["blocks"]),restores=0,
             physical_rows=hi-pages[0]["rows_before"],bank_growth=r-pages[0]["bank_before"],
             decisions=sum(len(z["decisions"])for z in pages),episodes=total("episodes"),steps=total("stack_steps"),
             exec_allocs=total("exec_allocs"),theory_allocs=total("theory_allocs"),
             eval_calls=total("unique_eval_calls"),cache_hits=total("cache_hits"),
             model_fits=sum(z.get("review",{}).get("effort",{}).get("training_applications",0)for z in pages),
             model_inferences=sum(sum(v for k,v in z["cost"].items() if k.endswith("_calls")) for z in pages))
    return term,arm

READOUTS=("learner","copy","latest","mode","single","early","unguarded","ungated_self","old")
GATES=("forecast","assembly","recent","advantage","scope","revision","reuse","extension")

def shape(key):
    # Normalize stored syntax for identity only; no execution or prediction.
    def walk(x,b):
        if isinstance(x,int):
            assert 0<=x<b
            return b-x-1
        if x[0]=="L":
            v=walk(x[2],b+x[1])
            for _ in range(x[1]):v=(v,)
            return v
        assert len(x)==2 and x[0]!="D"
        return tuple(walk(t,b)for t in x)
    return walk(["L",key[0],key[1]],0)

def nested(shapes,ids):
    # Every candidate key here is closed. A syntactically equal relative
    # subtree of an earlier key is therefore closed at that earlier location.
    targets=defaultdict(list)
    for k in ids:targets[shapes[k]].append(k)
    found={}
    for i,tree in enumerate(shapes):
        if not targets:break
        jobs=[(tree,"")]
        while jobs:
            u,address=jobs.pop()
            if isinstance(u,int):continue
            if u in targets:
                for future in targets.pop(u):
                    if i<future:found[future]=[i,address]
            jobs.extend((j,address+str(k))for k,j in enumerate(u))
    return found

def survey(doc,p):
    cp=doc["state"];pages=cp["inquiry"]["pages"]
    assert cp["inquiry"]["header"]["readouts"]==list(READOUTS)
    cache=cp["app_cache"];shapes=[shape(k)for k in cp["id_key"]]
    # A duplicate earlier representation is not a new assembled structure.
    signature={i:digest(v)for i,v in enumerate(shapes)}
    origin=pages[0]["rows_before"];cut=None;records=[];ledger=[];es=Counter()
    reviews={};new=set();old_self={};short=[]
    for i,(f,x,y)in enumerate(cache):
        if y is not None and (f==x or f==y):old_self.setdefault(f,i)
    for z in pages:
        period=z["period"];last=z["rows_before"]
        hi=doc["periods"][str(period)][1]
        for tx in z["decisions"]:
            v=tx["pre"];d=v["forecasts"];f,x=v["pair"];y=tx["answer"];r=tx["row"]
            assert digest(v)==tx["seal"]and v["review"]==cut and set(d)==set(READOUTS)
            assert last<=v["before"]<=tx["after"]<=hi and 0<=max(f,x)<v["bank"]
            assert v["step"]<p["horizon"] and d["copy"]==signature[x]
            last=tx["after"]
            if r is not None:
                assert v["before"]<=r<last and cache[r][:2]==[f,x]
            if tx["status"]!="STOP":assert r is not None and cache[r][2]==y
            for name,k,j in (("latest",0,2),("mode",1,3)):
                value=v["context"][k];row=v["context"][j]
                assert (value is None)==(row is None)
                if row is not None:
                    assert 0<=row<v["before"] and cache[row][0]==f and cache[row][2]==value
                    assert signature[value]==d[name]
                else:assert d[name]is None
            if cut is None:assert d["learner"]is None
            else:
                es[tx["status"]]+=1;es["by_"+tx["kind"]]+=1
            if tx["status"]!="ANSWER":
                assert not tx["exact"] and tx["returned"]is None
                if cut is not None and d["learner"]is not None:es["unmeasured_forecast"]+=1
                continue
            assert signature[y]==tx["returned"]
            hits=set(tx["exact"])
            assert hits=={k for k,h in d.items()if h==signature[y]}
            if cut is None:continue
            eligible=tx["kind"]=="DIRECT" and f>=2 and f!=x
            if tx["kind"]=="DIRECT":
                assert last==v["before"]+1 and y<=v["bank"]
                if y==v["bank"]:new.add(y)
            fresh=y>=v["bank"]
            if not eligible and "learner"in hits:es["excluded_hits"]+=1
            records.append((period,cut,eligible,fresh,tx))
        if period%4==0:
            q=z["review"]
            assert q["through"]==hi and q["period"]==period and q["previous_cut"]==cut
            assert q["observations"]+q["unanswered"]==hi
            assert sum(t["training"]for t in q["procedures"].values())==q["observations"]
            reviews[period]=q;cut=period
            short.append(dict(period=period,observations=q["observations"],missing=q["unanswered"],
                              handles=len(q["procedures"]),effort=q["effort"]))
    assert cut==p["periods"]
    subtrees=nested(shapes,new)
    counts=Counter({k:0 for k in GATES})
    stats={q:{n:Counter(covered=0,right=0,win=0,loss=0)for n in READOUTS}
           for q in ("direct","new","novel")}
    bad=defaultdict(set);domains=defaultdict(Counter);winners={};mutual=[]
    examples=[];usage=[];rules={};checked=set()
    for period,cut,eligible,fresh,tx in records:
        v=tx["pre"];d=v["forecasts"];f,x=v["pair"];y=tx["answer"];r=tx["row"]
        hits=set(tx["exact"]);success="learner"in hits
        # Every original successful direct use of a winning return counts,
        # including primitive or self applications; distinguish role and birth.
        if tx["kind"]=="DIRECT":
            for k in sorted({f,x}&winners.keys()):
                a=winners[k]
                successor=fresh and y not in subtrees
                edge=dict(origin=a["row"],operand=k,source_period=a["period"],
                          period=period,row=r,pair=[f,x],answer=y,fresh=fresh,
                          prior_subtree=subtrees.get(y),role="both"if k==x==f else "head"if k==f else "argument")
                if period>a["period"]:
                    counts["reuse"]+=1
                    if successor:counts["extension"]+=1
                    usage.append(edge)
                else:es["same_period_return_uses"]+=1
        if not eligible:continue
        q=reviews[cut];model=q["procedures"].get(str(f),{})
        proc=model.get("learner");novel=fresh and y not in subtrees
        assert not success or proc is not None
        if proc and (cut,f)not in checked:
            checked.add((cut,f))
            assert q["through"]<=v["before"]
            assert len(proc["pair"])==2 and set(proc["pair"])<=set(proc["positive"])
            assert len({cache[i][2]for i in proc["support"]})>=2
            assert (proc["guard"]is not None)==bool(proc["adverse"])
            for field in ("positive","support","adverse","undefined"):
                assert all(0<=j<q["through"]and cache[j][0]==f and cache[j][2]is not None for j in proc[field])
        if d["learner"]is not None and not success:bad[cut,f].add(r)
        if proc and proc["guard"] is not None and d["ungated_self"]is not None and d["learner"]is None:
            mark="lost" if "ungated_self"in hits else "avoided"
            domains[cut,f][mark]+=1;es["guard_"+mark]+=1
        for key,allowed in (("direct",True),("new",fresh),("novel",novel)):
            if not allowed:continue
            es[key]+=1
            for n,h in d.items():
                a=stats[key][n]
                a["covered"]+=int(h is not None)
                a["right"]+=int(n in hits)
                if h is not None and d["learner"]is not None and h!=d["learner"]:
                    a["opposing"]+=1
                    a["win"]+=int(success);a["loss"]+=int(n in hits)
        if novel:
            # Compact forecast masks, so log comparison needs no native state.
            coverage=sum(1<<i for i,k in enumerate(READOUTS)if d[k]is not None)
            accurate=sum(1<<i for i,k in enumerate(READOUTS)if k in hits)
            ledger.append([period,r,f,x,y,coverage,accurate])
        if not(fresh and success):continue
        counts["forecast"]+=1
        assembled=novel and proc["assembled"]
        recent=max(proc["pair"])>=origin
        reason="subtree"if not novel else "assembly" if assembled else "simple"
        es["new_hit_"+reason]+=1
        item=dict(period=period,review=cut,row=r,ep=v["ep"],step=v["step"],pair=[f,x],
                  answer=y,presealed=tx["seal"],key=tx["returned"],actual_hits=tx["exact"],
                  classification=reason,prior_subtree=subtrees.get(y),
                  prior_self_role=old_self.get(f,len(cache))<q["through"],
                  pair_recent=recent,procedure_status=model["status"])
        code=f"{cut}:{f}"
        if code not in rules:
            evidence={k:proc[k]for k in ("code","guard","n","assembled","pair")}
            evidence["seeds"]=[[i,*cache[i]]for i in proc["pair"]]
            evidence["versions"]=dict(support=len(proc["support"]),adverse=len(proc["adverse"]),
                                      undefined=len(proc["undefined"]),proof=False)
            evidence["support_sample"]=proc["support"][:3]
            evidence["adverse_sample"]=proc["adverse"][:3]
            evidence["procedure_seal"]=digest(proc)
            rules[code]=evidence
        if assembled:
            winners[y]=item;counts["assembly"]+=1
            counts["recent"]+=int(recent)
            if not item["prior_self_role"]:es["assembly_no_self"]+=1
            if proc["guard"]:domains[cut,f]["assembly"]+=1
            previous=cut-4
            failures=sorted(bad[previous,f].intersection(proc["support"]))
            if model["status"]=="REVISE"and failures:
                assert previous in reviews
                item["old_errors_in_support"]=failures
                if max(proc["pair"])>=reviews[previous]["through"] and d["old"]is not None and "old"not in hits:
                    counts["revision"]+=1
                    item["corrected_old"]=d["old"]
        examples.append(item)
    for (u,f),n in domains.items():
        if n["assembly"] and n["avoided"]>n["lost"]:
            counts["scope"]+=1
        mutual.append([u,f,n["assembly"],n["avoided"],n["lost"]])
    table=stats["novel"]
    counts["advantage"]=int(bool(counts["assembly"])and
         all(table["learner"]["right"]>table[k]["right"] and table[k]["win"]>table[k]["loss"]
             for k in ("single","early")))
    assert counts["extension"]<=counts["reuse"]
    assert counts["revision"]<=counts["recent"]<=counts["assembly"]<=counts["forecast"]
    return dict(counts=dict(counts),opportunity=es,comparisons=stats,versions=short,
                decisions=examples,rules=rules,actual_use=usage,guard_rows=mutual,
                mask_fields=list(READOUTS),novel_log=ledger,
                forecast_cost=[z["cost"]for z in pages])

def analyse(c,home,seed):
    start=time.process_time();wall=time.monotonic()
    p=plan_for(c);check(home)
    assert home.resolve()==HOME
    _,_,origin=input_info(p,seed)
    mask=home/(c+"-pack");raw=json.loads((mask/f"{seed}.json").read_bytes())
    assert raw["cohort"]==c and raw["seeds"]==[seed] and card((mask/raw["name"]).read_bytes())=={k:raw[k]for k in ("bytes","sha256")}
    loc=home/c/str(seed);cuts={};costs={};reads={};data={};timing={}
    for m in ARMS:
        body=(loc/(m+".json.gz")).read_bytes();pin=card(body)
        assert json.loads((loc/(m+".seal")).read_bytes())==pin
        assert pin["sha256"]==raw["members"][f"{seed}/{m}.json.gz"]
        doc=json.loads(gzip.decompress(body));del body
        cuts[m],costs[m]=inspect(doc,m,p,seed,origin)
        reads[m]=survey(doc,p)
        timing[m]=doc["periods"]
        del doc
        gc.collect()
    counts=reads["T"]["counts"]
    out=dict(cohort=c,seed=seed,history105=p["history105"][str(seed)],status="ORIGINAL_LOG_CHECKED",
             reproduced=False,arms=list(ARMS),binding=raw,terminal=cuts,source=origin,steps=timing,
             histories=reads,history110=p["history110"],source_transport=p["source_transport"][str(seed)],
             counts=counts,resource=costs,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
