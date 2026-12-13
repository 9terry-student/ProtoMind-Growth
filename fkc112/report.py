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
    assert sum(len(z['turns']) for z in pages)==arm['episodes']
    assert sum(sum(map(len,z['turns']))for z in pages)==arm['steps']
    return term,arm

def unordered(key):return tuple(sorted(key.split("==")))
def history(cp,b):
    fresh={};earlier=set();later=defaultdict(list)
    for f in cp["joint_review"]["pages"]:
        t=f["period"]
        for i,r in enumerate(f["receipts"]):
            k=r["child"];key=unordered(k)
            if t>b and key not in earlier:
                fresh[t,i]=r
                for slot,a in enumerate(r["parents"]):later[a].append([t,i,slot,k,r["parents"]])
            earlier.add(key)
        earlier.update(unordered(k)for group in f["held"]for k in group)
    return fresh,later
def shape(key):
    # Independent iterative re-expression for chronological identity comparison.
    work=[("visit",["L",key[0],key[1]],0)];out=[]
    while work:
        tag,x,b=work.pop()
        if tag=="fold":
            r=out.pop();out.append((out.pop(),r))
        elif tag=="bind":
            for j in range(x):out.append((out.pop(),))
        elif type(x)is int:
            assert 0<=x<b
            out.append(b-x-1)
        elif x[0]=="L":
            work.append(("bind",x[1],0));work.append(("visit",x[2],b+x[1]))
        else:
            assert len(x)==2 and x[0]!="D"
            work.extend((("fold",None,0),("visit",x[1],b),("visit",x[0],b)))
    assert len(out)==1
    return out[0]

def signature(tree):
    jobs=[tree];d=sha256()
    while jobs:
        u=jobs.pop()
        if isinstance(u,int):d.update(("%d;"%u).encode())
        else:
            d.update(b"L"if len(u)==1 else b"A")
            if len(u)==2:jobs.append(u[1])
            jobs.append(u[0])
    return d.hexdigest()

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
    cp=doc["state"];pages=cp["inquiry"]["pages"];cache=cp["app_cache"]
    prior=cp["inquiry"]["prior"]["pages"][-1]["review"]
    arm=doc["arm"];slot=ARMS.index(arm);steps=len(cp["actions"]);actions=cp["actions"]
    assert cp["inquiry"]["header"]["views"]==list(ARMS)
    b=p["boundary"];end=p["periods"]
    assert prior["period"]==b and prior["through"]==pages[0]["rows_before"]
    cuts={q["period"]:q["review"]for q in pages if "review"in q};cuts[b]=prior
    assert sorted(cuts)==[b,*p["blocks"]]
    stats=Counter();demand=Counter();illustrations=defaultdict(list)
    shapes=[shape(x)for x in cp["id_key"]];names=[signature(y)for y in shapes]
    first={}
    for i,key in enumerate(names):first.setdefault(key,i)
    new=set();events={};tickets={};logs={};certs=[]
    def choice(x):return actions[x-1]if x else -1
    def desc(m):
        v=m["pre"]
        return [v["pair"],m["answer"],m["row"],m["status"],m["kind"],m["seal"]]
    def keep(label,entry):
        if len(illustrations[label])<3:illustrations[label].append(entry)
    def hit(a,y):return y is not None and a[0]==y
    for q in pages:
        t=q["period"];cut=(t-1)//4*4;last=q["rows_before"];hi=doc["periods"][str(t)][1]
        assert q["cut"]==cut and last>=cuts[cut]["through"]
        assert sum(map(len,q["turns"]))==q["cost"]["choice_positions"]
        if t%4==0:
            assert q["review"]["through"]==hi and q["review"]["previous_cut"]==cut
            assert "formation"in q
        demand.update(q["cost"])
        for ep,route in enumerate(q["turns"],1):
            assert 1<=len(route)<=p["horizon"]
            for i,u in enumerate(route):assert 0<=u<=steps
        for entry in q["offers"]:
            v=entry["pre"];ep=v["ep"];j=v["step"];key=(t,ep,j);route=q["turns"][ep-1]
            assert digest(v)==entry["seal"]and v["cut"]==cut and key not in tickets
            tickets[key]=entry
            s=sum(1 if a else -1 for a in route[:j])
            legal=[0 if s>=2 else 1,steps*int(s+1<=p["horizon"]-j)+int(s>=2)]
            assert v["legal"]==legal and s>=1
            a=route[j];views=v["views"]
            assert len(views)==4 and views[slot]==a and all(legal[0]<=i<sum(legal)for i in views)
            if a:assert v["x"]==choice(a)
            assert ("response_from"in v)==("on"in v)
            if v["sampled"]=="weighted":
                assert v["draw"]and len(v["draw"])<64 and legal[1]>1
                if "on"in v:
                    bits=[*v["match"][:1],*v["match"],False]
                    assert views==[v["on"][i]if z else v["off"][i]for i,z in enumerate(bits)]
            else:
                assert v["draw"]is None and len(set(views))==1
                assert (v["sampled"]=="forced")==bool(legal[1]==1)
            d,h,e=v["scores"]
            for i in range(2):
                assert d[i].bit_count()==h[i].bit_count()and (d[i]&1)==(h[i]&1)
                assert not ((d[i]|h[i]|e[i])&~(1|v["possible"]))
                assert bool(d[i]>>a&1)==(v["d"][i]is not None)
                assert bool(e[i]>>a&1)==(v["e"][i]is not None)
            for l in ("d","e"):
                for word in v[l]:
                    if word:assert first.get(word,len(names))>=v["bank"]
            if v["sampled"]=="weighted"and choice(views[0])!=choice(views[1]):
                stats["D_H_local_differences"]+=1
                assert bool(views[0])and bool(views[1])
            if v["sampled"]=="weighted"and choice(views[0])!=choice(views[2]):stats["D_E_local_differences"]+=1
            if v["sampled"]=="weighted"and choice(views[0])!=choice(views[3]):stats["D_N_local_differences"]+=1
        for event in q["decisions"]:
            v=event["pre"];ep=v["ep"];j=v["step"];key=(t,ep,j);f,x=v["pair"]
            assert q["turns"][ep-1][j]==0 and digest(v)==event["seal"]and v["review"]==cut
            assert key not in events and last<=v["before"]<=event["after"]<=hi
            assert 0<=f<v["bank"]and 0<=x<v["bank"]
            last=event["after"];events[key]=event;logs[event["seal"]]=key
            ticket=tickets.get(key)
            if ticket:
                r=ticket["pre"]
                assert [r["f"],r["x"]]==v["pair"]and all(r[k]==v[k]for k in ("g","d","e","bank","before"))
                assert ticket["seal"]==v["ticket"]
            else:assert not any(v["d"]+v["e"])and v["ticket"]is None
            y=event["answer"];row=event["row"]
            if row is not None:assert v["before"]<=row<last and cache[row][:2]==[f,x]
            if event["status"]!="STOP":assert row is not None and cache[row][2]==y
            if event["status"]=="ANSWER":
                assert y is not None and names[y]==event["returned"]
                if event["kind"]=="DIRECT":
                    assert row==v["before"]and last==row+1 and y<=v["bank"]
                    if y==v["bank"]:new.add(y)
            else:assert event["returned"]is None
            assert event["hits"]==[hit(v[k],event["returned"])for k in ("d","e")]
            stats["status_"+event["status"]]+=1;stats["source_"+event["kind"]]+=1
            for index,mode in enumerate(("d","e")):
                if v[mode][0]:
                    stats[mode+"_applied"]+=1
                    stats[mode+"_answered"]+=int(event["status"]=="ANSWER")
                    stats[mode+"_correct"]+=int(event["hits"][index])
                    model="learner"if index==0 else "early"
                    program=cuts[cut]["procedures"][str(f)][model]
                    assert program and max(program["pair"])<cuts[cut]["through"]
        assert last<=hi
    for key,ticket in tickets.items():
        pre=ticket["pre"]
        if "response_from"not in pre:continue
        t,ep,j=key;prev=(t,ep,j-1)
        assert logs[pre["response_from"]]==prev
        v=events[prev]
        assert v["status"]=="ANSWER" and pre["match"]==[
            bool(v["hits"][i] and v["pre"][mode][1])for i,mode in enumerate(("d","e"))]
        stats["response_"+pre["sampled"]]+=1
        if pre["sampled"]=="weighted":
            assert pre["on"][3]==pre["off"][3]
            if pre["on"][0]==0 and pre["off"][0]!=0:
                stats["on_off_difference"]+=1;stats["on_off_match"]+=int(pre["match"][0])
    inside=nested(shapes,new)
    def fresh(v):
        return bool(v and v["status"]=="ANSWER"and v["kind"]=="DIRECT"and
            v["answer"]==v["pre"]["bank"]and v["answer"]not in inside and
            v["pre"]["pair"][0]>=2 and len(set(v["pre"]["pair"]))==2)
    def anchored(ticket):
        if not ticket:return False
        v=ticket["pre"];a,w,e,n=v["views"]
        if not a or v["sampled"]!="weighted"or "on"in v:return False
        if v["views"][slot]!=a or not v["d"][0] or choice(a)in (choice(w),choice(n)):return False
        return not any(v["scores"][1][0]>>i&1 for i in range(1,steps+1)if choice(i)==choice(a))
    def item(key,entry,tx):
        t,ep,j=key
        return dict(t=t,ep=ep,step=j,chosen=entry["pre"]["views"][slot],views=entry["pre"]["views"],
                    d=entry["pre"]["d"],e=entry["pre"]["e"],before=entry["pre"]["before"],
                    proposal=entry["seal"],observation=desc(tx)if tx else None)
    paths=[];rows={};origin_rows=defaultdict(list)
    for key,ticket in tickets.items():
        t,ep,j=key;v=ticket["pre"]
        if v["d"][0]and v["views"][slot]>0:
            stats["calculated_push"]+=1;stats["two_projected_push"]+=int(bool(v["d"][1]))
        if not anchored(ticket):continue
        stats["influence"]+=1;stats["influence_E_disagrees"]+=int(choice(v["views"][2])!=v["x"])
        stats["influence_two_projected"]+=int(bool(v["d"][1]))
        tx=events.get((t,ep,j+1))
        keep("influence",item(key,ticket,tx))
        if not tx:continue
        pre=tx["pre"];assert pre["pair"]==[v["f"],v["x"]]and all(pre[k]==v[k]for k in ("d","e","g","before","bank"))
        stats["completed"]+=1;stats["influence_answer"]+=int(tx["status"]=="ANSWER")
        stats["influence_fresh"]+=int(fresh(tx))
        stats["influence_miss"]+=int(tx["status"]=="ANSWER"and not tx["hits"][0])
        if fresh(tx)and tx["hits"][0]:
            row=tx["row"];assert row not in rows
            rows[row]=(t,key,tx)
            stats["first"]+=1;stats["first_optional"]+=int(tickets[t,ep,j+1]["pre"]["sampled"]!="forced")
            keep("first",item(key,ticket,tx));origin_rows[tx["answer"]].append([t,row])
    for key,tx in events.items():
        if not fresh(tx):continue
        t,ep,j=key
        stats["fresh_direct"]+=1
        if tx["hits"][0]:stats["fresh_correct"]+=1
        next_k=(t,ep,j+1);second=events.get(next_k)
        pre=tx["pre"];after=tickets.get(next_k)
        composed=bool(pre["d"][1]and tx["hits"][0])
        if composed:
            assert after and after["pre"]["match"][0]and after["pre"]["response_from"]==tx["seal"]
            stats["two_first"]+=1
            stats["two_first_"+after["pre"]["sampled"]]+=1
        if not fresh(second):continue
        assert second["pre"]["pair"]==[pre["g"],tx["answer"]]
        stats["physical_pair"]+=1
        if not composed or pre["d"][1]!=second["returned"]:continue
        v=after["pre"];stats["two_exact"]+=1
        changed=bool(v["sampled"]=="weighted"and v["on"][0]==0 and v["off"][0]!=0)
        s=dict(t=t,ep=ep,apply=j,first=desc(tx),second=desc(second),advance=pre["d"],early=pre["e"],
            response=after["seal"],response_class=v["sampled"],off=v["off"],on=v["on"],branch=changed)
        if changed:
            stats["reactive"]+=1;keep("reactive",s)
        if tx["row"] not in rows:continue
        prior=tickets[t,ep,j-1];x=prior["pre"]
        strict=bool(choice(x["views"][2])!=x["x"]and x["e"]!=x["d"])
        stats["two"]+=1;stats["beyond_simple"]+=int(strict);stats["two_and_reactive"]+=int(changed)
        s.update(proposal=prior["seal"],views=x["views"],beyond_simple=strict)
        paths.append(s)
    # Descriptive cross-period use of actual steered fresh returns. A bank
    # operand alone is neither active proof nor necessity.
    for q in pages:
        t=q["period"]
        for i in range(q["rows_before"],doc["periods"][str(t)][1]):
            f,x,y=cache[i]
            for r in set((f,x))&origin_rows.keys():
                for older,row in origin_rows[r]:
                    if older<t and y is not None:
                        stats["later_operand"]+=1
                        keep("later_operand",[older,row,t,i,f,x,y])
    mid=b+4
    for row,(t,key,old) in rows.items():
        if t>mid:continue
        f=old["pre"]["pair"][0];proc=cuts[mid]["procedures"].get(str(f))
        model=proc and proc["learner"]
        if not model or row not in model["support"]or row not in model["pair"]:continue
        stats["fit_role"]+=1
        for (t2,e2,j2),event in events.items():
            if t2<=mid or event["pre"]["pair"][0]!=f or not fresh(event)or not event["hits"][0]:continue
            stats["learned_again"]+=1
            keep("learned_again",dict(earlier=[t,row],head=f,fit_status=proc["status"],pair=model["pair"],
                procedure_digest=digest(model),later=[t2,e2,j2],outcome=desc(event)))
            break
    fresh_laws,children=history(cp,b)
    reviews={q["period"]:q for q in cp["joint_review"]["pages"]}
    grounds={q["period"]:q["formation"]for q in pages if "formation"in q}
    for (t,i),event in fresh_laws.items():
        k=event["child"]
        if event["lane"]!="extract"or event["source"]=="iter_lift"or k not in reviews[t]["held"][0]:continue
        u=grounds[t];mapping=dict(u["grounds"]);typed=event["typed"];roles=typed["threshold_roles"]
        minimum=u["thresholds"][event["source"]];count=typed["support"]
        assert len(roles)==count and count>=minimum
        for g in sorted({g for _,terms in roles for g in terms}):
            physical=mapping.get(g,[])
            if len(physical)!=1 or physical[0]not in rows:continue
            row=physical[0];when,_,tx=rows[row]
            lost=[j for j,(_,terms)in enumerate(roles)if g in terms]
            if not t-4<when<=t or count-len(lost)>=minimum:continue
            later=[child for child in children[k]if child[0]>t]
            stats["theory"]+=1;stats["theory_parent"]+=int(bool(later))
            certs.append(dict(t=t,i=i,statement=k,row=row,origin=desc(tx),ground=g,
                  support=count,needed=minimum,lost=lost,terminal=k in reviews[end]["held"][0],
                  next_first_parent=later[:1]))
    stats["embedded_fresh"]=len(inside)
    return dict(counts=dict(stats),illustrations=dict(illustrations),physical_events=len(events),
                linked=certs,paths=paths,policy_costs=dict(demand),
                review_costs={t:cuts[t]["effort"]for t in p["blocks"]}),set(names)

def analyse(c,home,seed):
    start=time.process_time();wall=time.monotonic()
    p=plan_for(c);check(home)
    assert home.resolve()==HOME
    _,_,origin=input_info(p,seed)
    mask=home/(c+"-pack");by_arm={};banks={}
    loc=home/c/str(seed);cuts={};costs={};reads={};data={};timing={}
    for m in ARMS:
        raw=json.loads((mask/f"{seed}_{m}.json").read_bytes());by_arm[m]=raw
        assert raw["cohort"]==c and raw["seeds"]==[seed] and card((mask/raw["name"]).read_bytes())=={k:raw[k]for k in ("bytes","sha256")}
        assert raw["name"]==f"{c}_{seed}_{m}.zip" and list(raw["members"])==[f"{seed}/{m}.json.gz"]
        body=(loc/(m+".json.gz")).read_bytes();pin=card(body)
        assert json.loads((loc/(m+".seal")).read_bytes())==pin
        assert pin["sha256"]==raw["members"][f"{seed}/{m}.json.gz"]
        doc=json.loads(gzip.decompress(body));del body
        cuts[m],costs[m]=inspect(doc,m,p,seed,origin)
        reads[m],banks[m]=survey(doc,p)
        timing[m]=doc["periods"]
        del doc
        gc.collect()
    metrics={m:reads[m]["counts"] for m in ARMS}
    counts=dict(metrics["D"])
    totals={m:sum(costs[m][k]for k in ("exec_allocs","theory_allocs"))for m in ARMS}
    assert all(v>0 for v in totals.values())
    differences={}
    for m in ARMS[1:]:
        a=counts.get("physical_pair",0);other=metrics[m].get("physical_pair",0)
        differences[m]=[a-other,a*totals[m]-other*totals["D"]]
    ahead=all(min(v)>0 for v in differences.values())
    exclusive=0
    for chain in reads["D"]["paths"]:
        chain["available"]=[m for m in ARMS[1:]if chain["advance"][1]in banks[m]]
        if chain["beyond_simple"]and not chain["available"]:exclusive+=1
    counts.update(exclusive=exclusive,more_pairs=int(ahead),benefit=int(ahead and exclusive>0))
    out=dict(cohort=c,seed=seed,history105=p["history105"][str(seed)],status="ORIGINAL_LOG_CHECKED",
             reproduced=False,arms=list(ARMS),binding=by_arm,terminal=cuts,source=origin,steps=timing,
             histories=reads,history110=p["history110"],source_transport=p["source_transport"][str(seed)],
             history111=p["history111"],input_report111=p["reports111"][str(seed)],source_110=p["source_110"][str(seed)],
             physical_margin_vs_controls=differences,counts=counts,resource=costs,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
