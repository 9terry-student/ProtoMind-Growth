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
    assert cp["inquiry"]["header"]["views"]==["D","H","E","N"] and arm=="D"
    assert cp["inquiry"]["header"]["measured"]==p["developmental_shadows"][:3]
    b=p["boundary"];end=p["periods"]
    assert prior["period"]==b and prior["through"]==pages[0]["rows_before"]
    cuts={q["period"]:q["review"]for q in pages if "review"in q};cuts[b]=prior
    assert sorted(cuts)==[b,*p["blocks"]]
    stats=Counter();demand=Counter()
    shapes=[shape(x)for x in cp["id_key"]];names=[signature(y)for y in shapes]
    first={}
    for i,key in enumerate(names):first.setdefault(key,i)
    new=set();events={};tickets={};logs={}
    def choice(x):return actions[x-1]if x else -1
    def desc(m):
        v=m["pre"]
        return [v["pair"],m["answer"],m["row"],m["status"],m["kind"],m["seal"]]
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
            sh=v.get("shadow")
            if sh is not None:
                assert v["sampled"]=="weighted"and "on"not in v and legal[0]+legal[1]>1
                assert len(sh["scores"])==len(sh["projections"])==len(sh["views"])==3
                assert all(legal[0]<=u<sum(legal)for u in sh["views"])
                if a:assert sh["head"]==v["f"] and legal[0]<=sh["focal"]<sum(legal)
                else:assert sh["focal"]is None
                for masks,proj in zip(sh["scores"],sh["projections"],strict=True):
                    assert len(masks)==len(proj)==2
                    assert (masks[0]&masks[1])==masks[1] and not(masks[0]&~(1|v["possible"]))
                    for i,word in enumerate(proj):
                        assert bool(masks[i]>>a&1)==bool(word)
                        if word:assert first.get(word,len(names))>=v["bank"]
                if cut==b:
                    assert sh["scores"]==[d]*3 and sh["projections"]==[v["d"]]*3
                    assert sh["views"]==[a]*3 and (not a or sh["focal"]==a)
                elif cut==b+4:
                    assert sh["scores"][0]==sh["scores"][1]and sh["views"][0]==sh["views"][1]
                    assert sh["projections"][0]==sh["projections"][1]
                if a:assert sh["projections"][0][0]==sh["projections"][2][0]
                stats["nonempty_comparison"]+=1
                for i,tag in enumerate(("previous","initial","local")):
                    diff=choice(a)!=choice(sh["views"][i])
                    stats["moved_vs_"+tag]+=int(diff)
                    if d==sh["scores"][i]:assert a==sh["views"][i]
                if a and d==sh["scores"][2]:assert a==sh["focal"]
            elif v["sampled"]=="weighted"and "on"not in v and legal[0]+legal[1]>1:
                assert not d[0]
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
    # No alternative execution, learner fit or reproduction. Attribute actual
    # choices only to the prospective views recorded on the very same draw.
    def code_tags(model):
        if not model:return False
        tags=set();todo=[model["code"]]
        while todo:
            op,*sub=todo.pop()
            tags.add(op)
            if op in ("a","l"):todo.extend(sub)
        return "a"in tags and "s"in tags

    def altered(model,old):
        if not old:return "new"
        code=old["code"]!=model["code"];guard=old.get("guard")!=model.get("guard")
        return "both"if code and guard else "code"if code else "guard"if guard else "same"

    def roles(m,lo,hi):
        if not m:return [],[],[]
        assert max(m["pair"])<hi and all(0<=x<hi for x in m["support"]+m["adverse"]+m["undefined"])
        generating=sorted(x for x in m["pair"] if lo<=x and x in m["support"])
        adverse=[x for x in m["adverse"] if lo<=x]
        support=[x for x in m["support"] if lo<=x]
        return generating,adverse,support
    def application(key):
        t,ep,j=key
        return events.get((t,ep,j+1))
    def qualified(tx):
        return tx and tx["kind"]=="DIRECT"and tx["status"]=="ANSWER"
    def aliases(i,sc):
        return any(sc[0]>>x&1 for x in range(1,steps+1)if choice(x)==choice(i))
    through={t:z["through"]for t,z in cuts.items()}
    events_by_row={};fault=defaultdict(list);previous_steer={};opened={};earned={};altered_at={}
    for key,tx in events.items():
        if not qualified(tx):continue
        i=tx["row"];assert i not in events_by_row
        events_by_row[i]=(key,tx)
        if not tx["pre"]["d"][0]:continue
        if not tx["hits"][0]:
            fault[tx["pre"]["review"]+4,tx["pre"]["pair"][0]].append(i)
            stats["direct_miss"]+=1
    for key,entry in tickets.items():
        if not anchored(entry):continue
        stats["influence"]+=1
        tx=application(key)
        if not qualified(tx):continue
        r=tx["row"];previous_steer[r]=[list(key),entry["seal"],tx["hits"][0]]
        stats["influenced_direct"]+=1
        stats["influenced_exact_fresh"]+=int(bool(fresh(tx)and tx["hits"][0]))
    for t in p["blocks"]:
        lo=through[t-4];hi=through[t]
        for name,case in cuts[t]["procedures"].items():
            f=int(name);model=case["learner"];status=case["status"]
            last=cuts[t-4]["procedures"].get(name,{}).get("learner")
            stats["review_"+status]+=1
            if not model:
                assert status==("WITHDRAW" if last else "UNRESOLVED")
                continue
            change=altered(model,last)
            assert status==("PROPOSE" if not last else "MAINTAIN" if change=="same"else "REVISE")
            if status not in ("REVISE","PROPOSE") or not code_tags(model):continue
            gen,bad,supp=roles(model,lo,hi)
            assert all(cache[j][0]==f and cache[j][2]is not None for j in gen+bad+supp)
            misses=fault[t,f]
            assert all(lo<=i<hi for i in misses)
            stats["candidate_"+status]+=1
            stats["candidate_from_new_pair"]+=int(bool(gen))
            stats["candidate_new_adverse"]+=int(bool(bad or misses))
            stats["candidate_prior_steered"]+=int(any(i in previous_steer for i in gen))
            stats["candidate_ends_window"]+=int(t==end)
            altered_at[t,f]=dict(status=status,change=change,gen=gen,guard_bad=bad,misses=misses,
                  old_structural=code_tags(last),new_support=len(supp),pair=model["pair"],
                  guard=model.get("guard"),control_guard=last.get("guard")if last else None,
                  code_digest=digest(model["code"]),previous_digest=digest(last["code"])if last else None)
    worked=set();new_paths=[];diversions=[];started={};outcome_by_id={};contacts=[]
    for key,entry in sorted(tickets.items()):
        v=entry["pre"];z=v.get("shadow");t,ep,j=key;cut=v["cut"]
        if z is None or cut==b:continue
        a,h,e,n=v["views"];prev,init,part=z["views"];f=z["head"]
        prior=z["projections"];sc=z["scores"]
        if part>0 and choice(part)==choice(prev) and choice(part)!=choice(a):
            changed=cuts[cut]["procedures"].get(str(f),{}).get("status")
            if changed in ("REVISE","WITHDRAW") and sc[2][0]>>part&1 and not aliases(part,v["scores"][0]):
                stats["priority_lost"]+=1
                if fault[cut,f]:
                    stats["adverse_diversion"]+=1
                    i=fault[cut,f][0];loss=events_by_row[i]
                    diversions.append(dict(key=key,head=f,change=changed,adverse=desc(loss[1]),miss_time=loss[0],
                        miss_forecast=loss[1]["pre"]["d"],ticket=entry["seal"],old=part,old_item=choice(part),actual=a))
        if not a or not v["d"][0]:continue
        role=altered_at.get((cut,f))
        if role is None:
            stats["unchanged_push"]+=1;continue
        stats["changed_push"]+=1;worked.add((cut,f))
        if prior[0][0]==v["d"][0]:
            stats["changed_but_same_first"]+=1;continue
        stats["newly_projected_push"]+=1
        if choice(part)==choice(a):continue
        stats["local_push"]+=1
        if not(role["gen"]or role["guard_bad"]or role["misses"]):
            stats["no_new_role"]+=1;continue
        stats["developed"]+=1
        tx=application(key)
        rec=dict(**item(key,entry,tx),cut=cut,head=f,arg=choice(a),role=role,old_views=z["views"],
                 focal=z["focal"],projections=prior,stale_zero=prior[0][0]is None,
                 anchored=anchored(entry),developed=True,constructed=False,opening=False)
        new_paths.append(rec)
        if not tx:continue
        assert tx["pre"]["pair"]==[f,choice(a)] and tx["pre"]["d"][0]==v["d"][0]
        stats["developed_applied"]+=1
        stats["developed_answered"]+=int(tx["status"]=="ANSWER")
        stats["developed_miss"]+=int(tx["status"]=="ANSWER"and not tx["hits"][0])
        if not (fresh(tx) and tx["hits"][0]):continue
        stats["constructed"]+=1;rec["constructed"]=True
        stats["with_focal_difference"]+=int(choice(z["focal"])!=choice(a))
        stats["with_initial_absence"]+=int(prior[1][0]!=v["d"][0])
        if prior[1][0]==v["d"][0] or choice(a)in [choice(i)for i in [prev,init,n,z["focal"]]]:continue
        i=tx["row"]
        assert i not in opened and through[cut]<=i
        stats["opening"]+=1;rec["opening"]=True
        stats["opening_"+role["status"]]+=1
        stats["opening_"+role["change"]]+=1
        stats["opening_early_exact"]+=int(v["e"][0]==v["d"][0])
        stats["opening_early_chooses"]+=int(choice(e)==choice(a))
        stats["opening_anchored"]+=int(anchored(entry))
        stats["opening_past_miss"]+=int(bool(role["misses"]))
        if role["status"]=="REVISE" and role["old_structural"]:
            stats["revision"]+=1;rec["revision"]=True
        rec["directed"]=[[r,*previous_steer[r]] for r in role["gen"] if r in previous_steer]
        rec["upstream"]=[[r,opened[r]["proposal"]]for r in role["gen"] if r in opened]
        if rec["directed"]:stats["self_directed"]+=1
        if rec["upstream"]:stats["second_generation"]+=1
        rec["bridge"]=[]
        for r in role["gen"]:
            if r not in events_by_row:continue
            bridge_key,btx=events_by_row[r]
            assert btx["pre"]["pair"][0]==f
            for y in sorted(set(btx["pre"]["pair"])&earned.keys()):
                first_row=earned[y];earlier_key,early=events_by_row[first_row]
                if first_row>=r or early["pre"]["pair"][0]==f:continue
                assert earlier_key<bridge_key<key
                rec["bridge"].append(dict(origin=first_row,steering=previous_steer[first_row],product=y,
                    actual=desc(early),bridge=desc(btx),bridge_key=bridge_key,
                    bridge_fresh=fresh(btx),bridge_forecast=btx["hits"][0],
                    later_period=earlier_key[0]<bridge_key[0],was_opening=first_row in opened))
        if rec["bridge"]:stats["other_head"]+=1
        if any(u["was_opening"]for u in rec["bridge"]):stats["bridge_from_opening"]+=1
        rec["last_period"]=t==end
        rec["last_block"]=cut+4==end
        opened[i]=rec;outcome_by_id[tx["answer"]]=i
        assert all(through[cut-4]<=r<through[cut] for r in role["gen"])
    for r,rec in opened.items():
        head=str(rec["head"]);cut=rec["cut"]
        now=cuts[cut]["procedures"][head]["learner"]
        rec["status_after"]=[[u,cuts[u]["procedures"][head]["status"],
            bool(cuts[u]["procedures"][head]["learner"] and
                 altered(cuts[u]["procedures"][head]["learner"],now)=="same")]for u in p["blocks"]if u>cut]
        stats["opening_same_at_end"]+=int(rec["status_after"][-1][2])
        if rec["status_after"][0][2]:stats["opening_maintained_first_review"]+=1
    stats["distinct_changed_push_heads_by_review"]=len(worked)
    stats["opening_heads"]=len({z["head"]for z in opened.values()})
    stats["opening_roles"]=len({(z["head"],z["cut"])for z in opened.values()})
    for key,tx in events.items():
        if not qualified(tx):continue
        t=key[0]
        for y in sorted(set(tx["pre"]["pair"])&outcome_by_id.keys()):
            r=outcome_by_id[y];rec=opened[r]
            if rec["t"]>=t:continue
            stats["later_direct_operand"]+=1
            ok=fresh(tx)
            if ok:stats["later_extension"]+=1
            contacts.append(dict(origin=r,when=key,operand=y,answer=desc(tx),extension=ok,anticipated=tx["hits"][0]))
    stats["embedded_fresh"]=len(inside)
    stats["fresh_direct"]=sum(fresh(tx)for tx in events.values())
    stats["fresh_correct"]=sum(fresh(tx)and tx["hits"][0]for tx in events.values())
    stats["opening_terminal_block"]=sum(int(z["last_block"]) for z in opened.values())
    stats["opening_seen_later"]=len({x["origin"] for x in contacts})
    return dict(counts=dict(stats),paths=new_paths,diversions=diversions,contacts=contacts,
          physical_events=len(events),policy_costs=dict(demand),review_costs={t:cuts[t]["effort"]for t in p["blocks"]})

def analyse(c,home,seed):
    start=time.process_time();wall=time.monotonic()
    p=plan_for(c);check(home)
    assert home.resolve()==HOME
    _,_,origin=input_info(p,seed)
    mask=home/(c+"-pack");by_arm={}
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
        reads[m]=survey(doc,p)
        timing[m]=doc["periods"]
        del doc
        gc.collect()
    metrics={m:reads[m]["counts"] for m in ARMS}
    counts=dict(metrics["D"])
    totals={m:sum(costs[m][k]for k in ("exec_allocs","theory_allocs"))for m in ARMS}
    assert all(v>0 for v in totals.values())
    out=dict(cohort=c,seed=seed,history105=p["history105"][str(seed)],status="ORIGINAL_LOG_CHECKED",
             reproduced=False,arms=list(ARMS),binding=by_arm,terminal=cuts,source=origin,steps=timing,
             histories=reads,history110=p["history110"],source_transport=p["source_transport"][str(seed)],
             history111=p["history111"],input_report111=p["reports111"][str(seed)],source_110=p["source_110"][str(seed)],
             history112=p["history112"],counts=counts,resource=costs,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
