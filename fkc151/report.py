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
from .head_log import audit as head_audit
from .use_log import trace_models
from .operational.h7 import restore as restore_head
from .outcomes import observe, TESTS
from .syntax import shape,signature,nested,contains
from .capacity import check
from .retention import HOME
from .archive import put_atomic
from .operational.clock_view import omit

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
             trial_calls=sum(sum(v for k,v in z["cost"].items()if k.startswith("trial_")and k.endswith("_calls"))for z in pages),
             trial_weight=sum(sum(v for k,v in z["cost"].items()if k.startswith("trial_")and k.endswith("_weight"))for z in pages),
             trial_pairs=sum(z["cost"].get("trial_pairs",0) for z in pages),
             measured_choice_bytes=sum(len(canon(d))-1 for z in pages for d in z["probes"]+z["seconds"]+z["returns"]+z["debits"]),
             return_calls=sum(z["cost"].get("return_L_calls",0)+z["cost"].get("return_C_calls",0) for z in pages),
             return_L_calls=sum(z["cost"].get("return_L_calls",0)for z in pages),
             return_C_calls=sum(z["cost"].get("return_C_calls",0)for z in pages),
             return_weight=sum(z["cost"].get("return_L_weight",0)+z["cost"].get("return_C_weight",0) for z in pages),
             return_L_weight=sum(z["cost"].get("return_L_weight",0)for z in pages),
             return_C_weight=sum(z["cost"].get("return_C_weight",0)for z in pages),
             return_history=sum(z["cost"].get("return_history",0)for z in pages),
             return_scan=sum(z["cost"].get("return_scan",0)for z in pages),
             return_pairs=sum(z["cost"].get("return_pairs",0)for z in pages),
             return_visits=sum(z["cost"].get("return_visits",0)for z in pages),
             head_calls=sum(sum(v for k,v in z["cost"].items()if k.startswith("head_")and k.endswith("_calls"))for z in pages),
             head_weight=sum(sum(v for k,v in z["cost"].items()if k.startswith("head_")and k.endswith("_weight"))for z in pages),
             measured_head_bytes=sum(len(canon(e["pre"]["head"]))-1 for z in pages for e in z["decisions"] if "head" in e["pre"]),
             model_inferences=sum(sum(v for k,v in z["cost"].items() if k.endswith("_calls")) for z in pages))
    openings=[len(canon(z["witness"]))-1 for z in pages if "witness" in z]
    assert len(openings)==3 and max(openings)<=8192
    arm["witness_bytes"]=sum(openings)
    arm["mask_pre_bytes"]=7*sum("om" in m["pre"] for z in pages for m in z["decisions"])
    arm["measured_choice_bytes"]+=arm["witness_bytes"]
    arm["measured_head_bytes"]+=arm["mask_pre_bytes"]
    for side in "AB":
        for suffix in ("train","rows","slots","used","tokens","decisions","test_slots","tests"):
            key="mask_"+side+"_"+suffix
            arm[key]=sum(z["cost"].get(key,0) for z in pages)
    for key in ("witness_heads","witness_eligible","witness_scan"):
        arm[key]=sum(z["cost"].get(key,0) for z in pages)
    for k in ("train","rows","slots","decisions","test_slots"):
        assert arm["mask_A_"+k]==arm["mask_B_"+k]
    assert arm["mask_A_slots"]==31*arm["mask_A_rows"]<=94860
    assert arm["mask_A_test_slots"]==5*arm["mask_A_decisions"]
    assert arm["mask_pre_bytes"]==7*arm["mask_A_decisions"]
    assert arm["measured_choice_bytes"]==arm["choice_bytes"]<=p["choice_volume_limit"]
    assert max(arm["return_L_calls"],arm["return_C_calls"])<=12288 and arm["return_calls"]<=24576
    assert arm["return_history"]==sum(len(z["decisions"]) for z in pages[16:28])
    assert arm["model_inferences"]==arm["trial_calls"]+arm["head_calls"]+arm["domain_calls"]+arm["return_calls"]
    assert arm["measured_head_bytes"]==arm["head_bytes"]<=p["head_volume_limit"]
    blocks=sum(len(canon(z["domain"]))-1 for z in pages if "domain" in z)
    calls=sum(len(canon(v["pre"]["domain"]))-1 for z in pages for v in z["decisions"] if "domain" in v["pre"])
    assert arm["domain_bytes"]==blocks+calls<=p["domain_volume_limit"]
    return term,arm,card(canon(f)[:-1])

def chronology(doc,shapes,names,later=None):
    """Read chronological IDs and stack symbols only; no construction/execution."""
    cp=doc["state"];pages=cp["inquiry"]["pages"];cache=cp["app_cache"]
    pairs=cp["id_pair"];periods=cp["id_period"]
    assert len(pairs)==len(periods)==len(names)==len(shapes)
    assert pairs[:2]==[None,None] and periods[:2]==[0,0]
    indexed={tuple(row[:2]):i for i,row in enumerate(cache)}
    assert len(cache)==len(indexed)
    def nat(k):return type(k)is int and k>=0
    events={};stats=Counter();trace={};opportunities=[]
    cursor,bank=0,2
    for q in pages:
        t=q["period"];cut=q["cut"];menu=q["actions"]
        frontier=doc["periods"][str(t)]
        assert cursor==q["rows_before"]==frontier[0] and bank==q["bank_before"]==frontier[2]
        assert all(nat(v) and v<bank for v in menu)
        it=iter(q["decisions"])
        for ep,route in enumerate(q["turns"],1):
            assert 1<=len(route)<=9
            stack=[]
            for j,a in enumerate(route):
                assert nat(a) and a<=len(menu)
                key=(t,ep,j)
                if later is not None and 21<=t<=32 and j==0:
                    assert a and not stack and menu[a-1]<bank
                    later.append((t,ep,cursor,bank))
                if a:
                    assert len(stack)+1<=9-j
                    stack.append((menu[a-1],j,"push"));continue
                assert len(stack)>=2
                right=stack.pop();left=stack.pop()
                x=right[0];f=left[0]
                assert nat(f) and nat(x) and max(f,x)<bank
                prior=indexed.get((f,x));is_cached=prior is not None and prior<cursor
                if is_cached:
                    result=cache[prior][2];stats["cached_root"]+=1;row=prior
                    assert result is None or nat(result) and result<bank
                else:
                    m=next(it);u=m["pre"]
                    assert key not in events and digest(u)==m["seal"]
                    assert [ep,j]==[u["ep"],u["step"]] and u["pair"]==[f,x]
                    assert u["g"]==(stack[-1][0] if stack else None) and u["review"]==cut
                    assert cursor==u["before"]<=m["after"]<=frontier[1] and nat(m["after"])
                    assert nat(u["bank"]) and nat(m["bank_after"])
                    assert bank==u["bank"]<=m["bank_after"]<=frontier[3]
                    if t<=16:assert "domain" not in u and "head" not in u
                    # The live lower and upper boundaries are exact, including
                    # admissions inside a rewrite and before this next contact.
                    for physical in range(cursor,m["after"]):
                        i,h,y=cache[physical]
                        assert nat(i) and nat(h) and max(i,h)<bank
                        if y is None:continue
                        assert nat(y) and y<=bank
                        if y==bank:
                            assert y<len(pairs) and pairs[y]==[i,h] and periods[y]==t
                            bank+=1
                    assert bank==m["bank_after"]
                    kind=m["kind"];status=m["status"];result=m["answer"];row=m["row"]
                    assert kind in ("DIRECT","FALLBACK","RULE","UNEVALUATED","REWRITE_STOP")
                    assert status in ("ANSWER","NONE","STOP")
                    if row is not None:
                        assert nat(row) and cursor<=row<m["after"] and prior==row and cache[row][:2]==[f,x]
                        if status!="STOP":assert cache[row][2]==result
                    else:assert status=="STOP" and (prior is None or prior>=m["after"])
                    if status=="ANSWER":
                        assert nat(result) and result<bank and row is not None and names[result]==m["returned"]
                    else:assert result is m["returned"] is None
                    if kind=="DIRECT":
                        assert row==cursor and m["after"]==cursor+1 and status!="STOP"
                        assert bank==u["bank"]+int(result==u["bank"]) and "bridge" not in m
                    if "bridge" in m:
                        br=m["bridge"]
                        assert br["snapshot_index"]==cut//4-1 and br["refs"] and cut>=4
                        assert all(nat(i) and doc["snapshots"][str(cut)][i]==key0 for i,key0 in br["refs"])
                    cursor=m["after"];events[key]=m;stats[kind]+=1;stats[status]+=1
                # Compact read-only ancestry of both operands. A hit on a
                # cached route is not itself a new measured physical record.
                mode="cached" if is_cached else "measured"
                trace[key]=dict(pair=[f,x],row=row,answer=result,mode=mode,
                                input_steps=[[k[1],k[2]]for k in (left,right)])
                if result is None:assert j+1==len(route)
                else:stack.append((result,j,mode))
        assert next(it,None)is None and cursor==frontier[1] and bank==frontier[3]
    assert (cursor,bank)==(len(cache),len(pairs))
    return events,dict(stats),trace,opportunities

def survey(doc,p):
    cp=doc["state"];pages=cp["inquiry"]["pages"];cache=cp["app_cache"]
    cuts={w["period"]:w["review"] for w in pages if "review" in w}
    shapes=[shape(k) for k in cp["id_key"]];names=[signature(y) for y in shapes]
    later=[]
    events,stats,trace,opportunities=chronology(doc,shapes,names,later)
    models=trace_models(cuts,cache)
    births={v["answer"] for v in events.values() if v["status"]=="ANSWER" and v["answer"]==v["pre"]["bank"]}
    inside=nested(shapes,births)
    def fresh(v):
        return bool(v and v["status"]=="ANSWER" and v["kind"]=="DIRECT" and
                    v["answer"]==v["pre"]["bank"] and v["answer"] not in inside and
                    v["pre"]["pair"][0]>=2 and v["pre"]["pair"][0]!=v["pre"]["pair"][1])
    windows={}
    for q in pages[:16]:
        assert not q["cost"] and not any("domain" in e["pre"] or "head" in e["pre"] for e in q["decisions"])
    for b in (16,24):
        stream=pages[b:b+8];subset={a:v for a,v in events.items() if b<a[0]<=b+8}
        panel=domain_audit(doc["seed"],b,stream,subset,cache,cuts,shapes)
        # Descriptive split only. The domain Q calibration is not a local
        # forecast vote. All six Z readings are intact in the original.
        gates={}
        for cut in (b,b+4):
            d=pages[cut]["domain"];learned=d["G"]
            gates[str(cut)]=dict(code=digest(learned["code"]) if learned else None,
                cells=len(d["panels"]),donors=len(d["donors"]),qualification=len(d["proof"]),
                fallback=d["tables"][-1].get("/",[0,0,0]))
        windows[str(b)]=dict(contacts=len(subset),new_direct=sum(map(fresh,subset.values())),
            panels=len(panel["inventory"]),Z=len(panel["contacts"]),gates=gates)
    rec=head_audit(doc["seed"],pages[16:],{a:v for a,v in events.items() if a[0]>16},cuts,names)
    assert not opportunities and not any(p["probes"] or p["seconds"] for p in pages)
    assert not any(key.startswith("trial_") for p in pages for key in p["cost"])
    # Preserve signed event views, supply an exact separate decoded head to the arithmetic auditor.
    view={a:(dict(m,pre=dict(m["pre"],head=restore_head(m["pre"]["head"])))
             if "head" in m["pre"] else m) for a,m in events.items()}
    result=observe(doc["seed"],rec,view,trace,cuts,pages,cache,shapes,names,fresh,contains,later)
    assert set(result["counts"])==set(TESTS) and set(TESTS)==set(json.loads((Path(__file__).parent/"registry/ENDPOINTS.json").read_bytes()))
    return dict(counts=result["counts"],transfer=result,windows=windows,reviews=models,events=stats,
                embedded_births=len(inside),strict_births=sum(map(fresh,events.values())))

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
