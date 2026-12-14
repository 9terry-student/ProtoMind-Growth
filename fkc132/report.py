"""Arithmetic, identity, and chronology of sealed original trajectories only.
No policy call, refit, theorem proving, alternate execution or actor reconstruction.
"""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json,gzip,gc,time,sys,resource
from .pack import canon,card
from .source import ARMS,plan_for,inputs
from .domain_log import audit as domain_audit
from .transfer_readout import score as domain_score
from .twice_log import audit as twice_audit
from .twice_readout import score as twice_score
from .review_transfer import score,TESTS
from .syntax import shape,signature,nested,contains
from .capacity import check
from .retention import HOME
from .archive import put_atomic
from .operational.clock_view import omit

# Evaluator only. Never passed to the autonomous process.
TARGET="e209af72132c1eb84bf6f686ace09e55993d534798a5cef31e21516806b9e4af"
def digest(v):return sha256(canon(v)[:-1]).hexdigest()

def inspect(doc,p,seed):
    assert doc["arm"]=="D" and doc["seed"]==seed and not doc["restores"]
    cp=doc["state"];t=doc["end"]
    assert cp["core_version"]=="1.9.0+joint.cold" and cp["config"]==dict(inputs(p["cohort"]),seed=seed)
    assert t==cp["completed_periods"]==32 and not doc["initial_snapshot"] and doc["initial_snapshot_idx"]==-1
    f,book=cp["joint_review"],cp["inquiry"];pages=book["pages"]
    initial=doc["begin"]
    assert initial==doc["original"] and len(initial)==64
    genesis=dict(seed=seed,bank=2,actions=[0,1],cache=0,period=0,state_digest=initial)
    assert doc["genesis"]==genesis and book["prior"] is None
    assert book["header"]==dict(mode="D",start=0,seed=seed,anchor=initial,scheme="cold-sk/1",prior_seal=None)
    assert f["schema"]=="pure-sk/joint-history-candidate/1"
    assert f["origin"]==dict(kind="FRESH",period=0,seed=seed,prior_projection=[])
    assert doc["latest"]==digest(omit(cp))
    assert f["state"]==digest(omit({k:v for k,v in cp.items() if k not in ("inquiry","joint_review")}))
    for entry in (book,f):assert digest({k:v for k,v in entry.items() if k!="seal"})==entry["seal"]
    assert book["state"]==f["seal"]
    assert [q["period"] for q in pages]==list(range(1,33))
    assert [q["period"] for q in f["pages"]]==p["blocks"]==list(range(4,33,4))
    assert sorted(map(int,doc["ticks"]))==p["blocks"]==sorted(map(int,doc["snapshots"]))
    assert sorted(map(int,doc["periods"]))==list(range(1,33))==sorted(map(int,doc["step_times"]))
    joint=digest([f["schema"],f["origin"]]);stamp=digest(book["header"])
    logs=cp["period_logs"]
    hi,r,menu=0,2,2
    for z,rlog in zip(pages,logs,strict=True):
        j=z["period"];lo,end,n,last=doc["periods"][str(j)]
        assert (hi,r)==(lo,n) and z["previous"]==stamp and z["rows_before"]==lo<=end and z["bank_before"]==n<=last
        assert z["actions"]==cp["actions"][:menu] and len(z["actions"])==menu and z["actions"][:2]==[0,1]
        assert max(z["actions"])<n and len(set(z["actions"]))==menu
        assert z["ordered_tasks"]==0 and rlog["period"]==j and rlog["bank_size_delta"]==last-n
        assert rlog["period_target_cap"]==j*p["allocs_per_period"] and not rlog["dangling_or_cyclic_errors_cum"]
        assert 0<=rlog["promoted_count_delta"]<=(4 if j<=9 else 0)
        menu+=rlog["promoted_count_delta"]
        assert len(z["turns"])==rlog["episodes_delta"] and sum(map(len,z["turns"]))==rlog["stack_steps_delta"]
        stamp=digest(z);hi,r=end,last
        assert z["cut"]==(j-1)//4*4 and ("domain" in z)==(j in (17,21,25,29))
        if j%4==0:
            tick=doc["ticks"][str(j)];frame=f["pages"][j//4-1]
            assert frame["previous"]==joint
            joint=digest(frame)
            assert joint==tick["joint"] and stamp==tick["notebook"]
            assert len(frame["assessment"])<=p["visits"] and z["review"]["period"]==j
            assert digest(doc["snapshots"][str(j)])==tick["snapshot"]
            assert (hi,r)==(tick["rows"],tick["bank"])
            assert z["review"]["through"]==hi and z["review"]["previous_cut"]==j-4
        else:assert "review" not in z
    assert stamp==book["tip"] and joint==f["tip"]
    assert len(cp["actions"])==menu and len(cp["id_key"])==r and len(cp["app_cache"])==hi
    term=dict(seed=seed,period=t,state_digest=doc["latest"],formation_head=joint,notebook_head=stamp)
    def total(k):return sum(i[k+"_delta"]for i in logs)
    arm=dict(doc["resource"],reviews=len(p["blocks"]),restores=0,
             physical_rows=hi-pages[0]["rows_before"],bank_growth=r-pages[0]["bank_before"],
             decisions=sum(len(z["decisions"])for z in pages),episodes=total("episodes"),steps=total("stack_steps"),
             exec_allocs=total("exec_allocs"),theory_allocs=total("theory_allocs"),
             eval_calls=total("unique_eval_calls"),cache_hits=total("cache_hits"),
             model_fits=sum(z.get("review",{}).get("effort",{}).get("training_applications",0)for z in pages),
             domain_fits=sum(e.get("training_applications",0) for z in pages if "domain" in z for e in z["domain"]["effort"].values()),
             qualification_calls=sum(z["domain"]["effort"]["Q"].get("qual_G_calls",0) for z in pages if "domain" in z),
             qualification_weight=sum(z["domain"]["effort"]["Q"].get("qual_G_weight",0) for z in pages if "domain" in z),
             qualification_attempts=sum(len(z["domain"]["proof"]) for z in pages if "domain" in z),
             domain_calls=sum(sum(v for k,v in z["cost"].items()if k.startswith("domain_")and k.endswith("_calls"))for z in pages),
             domain_weight=sum(sum(v for k,v in z["cost"].items()if k.startswith("domain_")and k.endswith("_weight"))for z in pages),
             twice_calls=sum(sum(v for k,v in z["cost"].items()if k.startswith("twice_")and k.endswith("_calls"))for z in pages),
             twice_weight=sum(sum(v for k,v in z["cost"].items()if k.startswith("twice_")and k.endswith("_weight"))for z in pages),
             measured_twice_bytes=sum(len(canon(e["pre"]["twice"]))-1 for z in pages for e in z["decisions"] if "twice" in e["pre"]),
             model_inferences=sum(sum(v for k,v in z["cost"].items() if k.endswith("_calls")) for z in pages))
    assert arm["measured_twice_bytes"]==arm["twice_bytes"]<=p["twice_volume_limit"]
    blocks=sum(len(canon(z["domain"]))-1 for z in pages if "domain" in z)
    calls=sum(len(canon(v["pre"]["domain"]))-1 for z in pages for v in z["decisions"] if "domain" in v["pre"])
    assert arm["domain_bytes"]==blocks+calls<=p["domain_volume_limit"]
    return term,arm,card(canon(f)[:-1])

def chronology(doc,shapes,names):
    # This is accounting on observed stack symbols, rows and answers only.
    # In particular, do not execute an APPLY, a scope predicate or a policy.
    cp=doc["state"];pages=cp["inquiry"]["pages"];cache=cp["app_cache"]
    indexed={tuple(row[:2]):i for i,row in enumerate(cache)}
    assert len(cache)==len(indexed)
    events={};stats=Counter()
    for q in pages:
        t=q["period"];cut=q["cut"];menu=q["actions"]
        cursor=q["rows_before"];bank=q["bank_before"]
        frontier=doc["periods"][str(t)]
        it=iter(q["decisions"])
        for ep,route in enumerate(q["turns"],1):
            assert 1<=len(route)<=9
            stk=[]
            for j,a in enumerate(route):
                assert type(a)is int and 0<=a<=len(menu)
                if a:
                    assert len(stk)+1<=9-j
                    stk.append(menu[a-1]);continue
                assert len(stk)>=2
                x=stk.pop();f=stk.pop()
                prior=indexed.get((f,x))
                if prior is not None and prior<cursor:
                    result=cache[prior][2];stats["cached_root"]+=1
                else:
                    m=next(it);u=m["pre"];key=t,ep,j
                    assert key not in events and digest(u)==m["seal"]
                    assert [ep,j]==[u["ep"],u["step"]] and u["pair"]==[f,x]
                    assert u["g"]==(stk[-1] if stk else None) and u["review"]==cut
                    assert cursor==u["before"]<=m["after"]<=frontier[1]
                    assert max(f,x)<bank<=u["bank"]<=frontier[3]
                    bank=u["bank"]
                    if t<=16:assert "domain" not in u and "twice" not in u
                    kind=m["kind"];status=m["status"];result=m["answer"];row=m["row"]
                    assert kind in ("DIRECT","FALLBACK","RULE","UNEVALUATED","REWRITE_STOP")
                    assert status in ("ANSWER","NONE","STOP")
                    if row is not None:
                        assert cursor<=row<m["after"] and prior==row and cache[row]==[f,x,result]
                    else:assert status=="STOP" and (prior is None or prior>=m["after"])
                    if status=="ANSWER":
                        assert type(result)is int and 0<=result<frontier[3] and row is not None and names[result]==m["returned"]
                    else:assert result is m["returned"] is None
                    if kind=="DIRECT":assert row==cursor and m["after"]==cursor+1
                    if "bridge" in m:
                        br=m["bridge"]
                        assert br["snapshot_index"]==cut//4-1 and br["refs"] and cut>=4
                        assert all(doc["snapshots"][str(cut)][i]==key0 for i,key0 in br["refs"])
                    cursor=m["after"];events[key]=m;stats[kind]+=1;stats[status]+=1
                if result is None:assert j+1==len(route)
                else:stk.append(result)
        assert next(it,None)is None and cursor==frontier[1]
    return events,dict(stats)

def survey(doc,p):
    cp=doc["state"];pages=cp["inquiry"]["pages"];cache=cp["app_cache"]
    cuts={w["period"]:w["review"] for w in pages if "review" in w}
    shapes=[shape(k) for k in cp["id_key"]];names=[signature(y) for y in shapes]
    events,stats=chronology(doc,shapes,names)
    births={v["answer"] for v in events.values() if v["status"]=="ANSWER" and v["answer"]==v["pre"]["bank"]}
    inside=nested(shapes,births)
    def fresh(v):
        return bool(v and v["status"]=="ANSWER" and v["kind"]=="DIRECT" and
                    v["answer"]==v["pre"]["bank"] and v["answer"] not in inside and
                    v["pre"]["pair"][0]>=2 and v["pre"]["pair"][0]!=v["pre"]["pair"][1])
    versions={};rows=[];windows={}
    for b in (16,24):
        stream=pages[b:b+8];subset={a:v for a,v in events.items() if b<a[0]<=b+8}
        panel=domain_audit(doc["seed"],b,stream,subset,cache,cuts,shapes)
        samples=twice_audit(doc["seed"],b,stream,subset,cuts,shapes,names)
        rows.extend(samples)
        predictions=twice_score(samples,subset,stream,shapes,fresh,contains,b)
        z=domain_score(panel,subset,shapes,fresh,contains,b,stream,cache)
        for cut in (b,b+4):
            learned=pages[cut]["domain"]["G"]
            versions[cut]=digest(learned["code"]) if learned else None
            assert versions[cut]==z["gates"][cut]["code"]
        # Diagnostic totals refer to a single eight-period slice, never to
        # the complete cross-review ballot. No replacement for absent G.
        windows[b]=dict(contacts=len(subset),new_direct=sum(map(fresh,subset.values())),
            scoped={k:z[k] for k in ("counts","census","gates","windows")},
            twice={k:v for k,v in predictions.items() if k!="records"},
            hits=[v for v in predictions["records"] if v["flags"]["first"] or v["flags"]["double"]])
    result=score(TARGET,versions,rows,events,shapes,fresh,contains)
    assert set(result["counts"])==set(TESTS)
    return dict(counts=result["counts"],transfer=result,windows=windows,identities=versions,
                evaluator_target=TARGET,events=stats,embedded_births=len(inside),strict_births=sum(map(fresh,events.values())))

def analyse(c,home,seed):
    start=time.process_time();wall=time.monotonic()
    p=plan_for(c);check(home)
    assert home.resolve()==HOME and seed in p["seeds"]
    mask=home/(c+"-pack");by_arm={}
    loc=home/c/str(seed);cuts={};costs={};reads={};data={};timing={}
    for m in ARMS:
        raw=json.loads((mask/f"{seed}_{m}.json").read_bytes());by_arm[m]=raw
        assert raw["cohort"]==c and raw["seeds"]==[seed] and card((mask/raw["name"]).read_bytes())=={k:raw[k]for k in ("bytes","sha256")}
        assert raw["name"]==f"{c}_{seed}_{m}.zip" and list(raw["members"])==[f"{seed}/{m}.json.gz"]
        body=(loc/(m+".json.gz")).read_bytes();pin=card(body)
        assert json.loads((loc/(m+".seal")).read_bytes())==pin
        assert pin["sha256"]==raw["members"][f"{seed}/{m}.json.gz"]
        assert len(body)<=1<<26
        import zlib
        gun=zlib.decompressobj(wbits=31)
        expanded=gun.decompress(body,p["maximum_body"]+1);del body
        assert len(expanded)<=p["maximum_body"] and gun.eof and not gun.unused_data and not gun.unconsumed_tail
        doc=json.loads(expanded);del expanded
        origin=doc["genesis"]
        cuts[m],costs[m],restored=inspect(doc,p,seed)
        reads[m]=survey(doc,p)
        timing[m]=doc["periods"]
        del doc
        gc.collect()
    counts=dict(reads["D"]["counts"])
    out=dict(joint_volume=restored,cohort=c,seed=seed,status="ORIGINAL_LOG_CHECKED",
             reproduced=False,arms=list(ARMS),binding=by_arm,terminal=cuts,source=origin,steps=timing,
             histories=reads,counts=counts,resource=costs,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
