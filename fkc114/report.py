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
    assert cp["inquiry"]["header"]["access"]==p["retrieval"] and cp["inquiry"]["header"]["witness_max"]==7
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
                    assert sh["scores"][1]==d and sh["projections"][1]==v["d"]
                    assert sh["views"][1]==a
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
    # Access receipts and arithmetic. No querying an unchosen action, no
    # application of a past program, no fitting, no rebuilding of the menu.
    from fractions import Fraction
    by_ep=defaultdict(list)
    for k,m in events.items():by_ep[k[:2]].append((k,m))
    def physical(m):return m["status"]=="ANSWER"and m["kind"]=="DIRECT"
    def code_tags(entry):
        if not entry:return False
        tags=set();todo=[entry["code"]]
        while todo:
            op,*sub=todo.pop();tags.add(op)
            if op in ("a","l"):todo.extend(sub)
        return {"a","s"}<=tags
    prior_cuts={z["period"]:z["review"]for z in cp["inquiry"]["prior"]["pages"] if "review"in z}
    assert b-4 in prior_cuts
    cuts[b-4]=prior_cuts[b-4]
    def validate(item,cut,kind):
        head=item["head"];case=cuts[cut]["procedures"][str(head)];model=case["learner"]
        assert head not in actions and code_tags(model) and head>=2
        assert item["status"]==case["status"]and item["training"]==case["training"]
        assert (case["status"]in ("PROPOSE","REVISE")if kind=="R"else case["status"]=="MAINTAIN")
        assert item["support"]==len(model["support"]) and item["rows"]==model["pair"]
        assert len(item["route"])in (3,5,7) and max(item["rows"])<cuts[cut]["through"]
        # Check the literal signed chronological evidence only, not a
        # shortest-path search and not a physical operation.
        values=[]
        for action,recorded,row in item["route"]:
            if action:
                assert row is None and 1<=action<=steps and choice(action)==recorded
            else:
                assert len(values)>=2 and 0<=row<cuts[cut]["through"]
                x=values.pop();f=values.pop()
                assert cache[row]==[f,x,recorded]and recorded is not None
            values.append(recorded)
        assert values==[head]
    records=[];books=[];products={};extensions=[]
    buckets={str(i):{k:Counter()for k in ("R","C","N")} for i in (3,5,7)}
    for page in pages:
        t=page["period"];cut=page["cut"];endrow=doc["periods"][str(t)][1]
        if t==cut+1:
            block=page["address_book"];pre=block["pre"]
            assert digest(pre)==block["seal"]and pre["cut"]==cut and pre["through"]==cuts[cut]["through"]
            changed={f:(s,w)for f,s,w in pre["candidates"]}
            assert len(changed)==len(pre["candidates"])
            assert set(changed)=={int(f)for f,m in cuts[cut]["procedures"].items()
                                  if m["status"]in ("PROPOSE","REVISE")and code_tags(m["learner"])}
            for f,(s,w)in changed.items():
                assert s==cuts[cut]["procedures"][str(f)]["status"]and w in (None,1,3,5,7)
                assert (w==1)==(f in actions)
                stats["changed"]+=1;stats["address_width_"+str(w)]+=1
            left=set(range(len(pre["options"])));used=set();routes=[]
            for entry in pre["options"]:
                for a in ("R","C"):
                    c=entry[a];validate(c,cut,a)
                    assert c["head"]not in used;used.add(c["head"])
                f=entry["R"]["head"];k=len(entry["R"]["route"])
                assert k==len(entry["C"]["route"])==changed[f][1]
                routes.append([f,entry["C"]["head"],k])
            stats["matched"]+=len(left)
            books.append(dict(cut=cut,seal=block["seal"],pairs=routes,availability=pre["candidates"]))
        else:assert "address_book"not in page
        ep_start=0;charged=0
        for ticket in page["addresses"]:
            v=ticket["pre"];ep=v["episode"];i=v["option"];lot=v["route"]
            assert digest(v)==ticket["seal"] and ep_start<ep<=len(page["turns"])
            assert v["cut"]==cut and v["book"]==block["seal"]and lot in ("R","C","N")
            assert v["offered"]==len(left) and i in left
            assert i==sorted(left)[int(float.fromhex(v["token"])*(steps+len(left)))]
            assert 0<=float.fromhex(v["draw"])<1 and 1<=v["ordinary"]<=steps
            assert page["rows_before"]<=v["before"]<=endrow
            left.remove(i);ep_start=ep
            entry=pre["options"][i];k=len(entry["R"]["route"])
            route=page["turns"][ep-1];r=entry["R"]["head"];c=entry["C"]["head"]
            recent=cuts[cut]["procedures"][str(r)]["learner"]
            rows=by_ep[t,ep]
            changed_first=choice(route[0])!=choice(v["ordinary"])
            paid=tuple(x-y for x,y in zip(ticket["end_paid"],v["paid"],strict=True))
            assert len(paid)==4 and min(paid)>=0 and paid[-1]==len(route)
            if lot=="N":
                assert route[0]==v["ordinary"]and "arrived"not in ticket
                arrival=None
            else:
                arrival=entry[lot]["head"]
                assert route[:k]==[x[0]for x in entry[lot]["route"]] and len(route)>k
                assert ticket["arrived"]==dict(step=k,head=arrival,before=v["before"],bank=v["bank"])
                prefix_paid=tuple(x-y for x,y in zip(ticket["arrival_paid"],v["paid"],strict=True))
                assert prefix_paid==(0,0,k//2,k)
                assert all(y[2]>k for y,m in rows)
                charged+=k
            details=[[a[2],*desc(m),m["hits"][0],fresh(m)]for a,m in rows]
            measured=[m for a,m in rows if physical(m)]
            contact=[m["row"]for m in measured if m["pre"]["pair"][0]==r]
            got=[m["row"]for m in measured if m["pre"]["pair"][0]==arrival]
            useful=[m["row"]for m in measured if fresh(m)and m["hits"][0]]
            first_push=tickets.get((t,ep,k))if lot!="N"else None
            tx=events.get((t,ep,k+1))if lot!="N"else None
            if tx:
                assert tx["pre"]["pair"]==[arrival,choice(route[k])] and route[k]>0
                assert tx["pre"]["bank"]==v["bank"]and tx["pre"]["before"]==v["before"]
            produced=bool(fresh(tx) and tx["hits"][0] and first_push and first_push["pre"]["d"][0]==tx["returned"])
            z=buckets[str(k)][lot]
            z.update(n=1,allocations=paid[0]+paid[1],cache_hits=paid[2],changed_first=int(changed_first),steps=len(route),uncached=len(rows),answers=len(measured),
                     head_contact=int(bool(got)),recent_contact=int(bool(contact)),fresh=sum(fresh(m)for m in measured),
                     utility=int(bool(useful)),hits=len(useful),immediate=int(produced))
            q=dict(t=t,ep=ep,cut=cut,index=i,lot=lot,k=k,seal=ticket["seal"],recent=r,peer=c,
                   ordinary=v["ordinary"],route=route,first_difference=changed_first,paid=paid,events=details,usable=useful,
                   contact=contact,recalled_contact=got,production=produced)
            records.append(q)
            stats["lot_"+lot]+=1;stats["utility_"+lot]+=int(bool(useful))
            stats["any_new_head_"+lot]+=int(bool(contact))
            if lot!="N":
                stats["immediate_"+lot]+=int(produced)
                stats["retrieval_steps_"+lot]+=k;stats["arrivals_"+lot]+=1
            if lot!="R":continue
            stats["access"]+=int(changed_first)
            stats["contact"]+=int(bool(contact))
            if not produced:continue
            stats["production"]+=1
            assert tx["row"]in useful and tx["row"]in contact
            y=tx["answer"];j=tx["row"];f=first_push["pre"];sh=f.get("shadow")
            assert y not in products and f["views"][0]==route[k] and f["f"]==r
            products[y]=q
            lo=cuts[cut-4]["through"];hi=cuts[cut]["through"]
            gen=sorted(x for x in recent["pair"] if lo<=x<hi and x in recent["support"])
            bad=[x for x in recent["adverse"]if lo<=x<hi]
            a,h,e,n=f["views"]
            old_absent=bool(sh and sh["projections"][0][0]!=f["d"][0])
            increment=bool((gen or bad)and f["sampled"]=="weighted" and old_absent and choice(a)!=choice(n))
            specific=increment and choice(e)!=choice(a) and f["e"][0]!=f["d"][0]
            after=cuts[cut+4]["procedures"][str(r)]
            enrolled=bool(after["learner"]and j in after["learner"]["support"])
            q.update(evidence=desc(tx),push=first_push["seal"],views=f["views"],priority=f["d"][0],
                     prior_absent=old_absent,prior_comparison=sh["projections"][0][0]if sh else None,
                     early_projection=f["e"][0],sample=f["sampled"],gen=gen,adverse=bad,
                     status=entry["R"]["status"],head_witness=entry["R"]["route"],pair=recent["pair"],
                     next_status=after["status"],incorporated=enrolled,increment=increment,specific=specific)
            stats["increment"]+=int(increment);stats["specific"]+=int(specific)
            stats["incorporated"]+=int(enrolled)
        assert page["address_remaining"]==sorted(left)
        assert charged==page["cost"].get("address_steps",0)
        if t==cut+4:
            books[-1]["unexercised"]=sorted(left);stats["unexercised"]+=len(left)
    assert stats["matched"]==stats["unexercised"]+sum(stats["lot_"+x]for x in "RCN")
    for key,tx in events.items():
        if not physical(tx):continue
        for y in sorted(set(tx["pre"]["pair"])&products.keys()):
            original=products[y]
            if original["t"]>=key[0]:continue
            stats["later_operand"]+=1;stats["extension"]+=int(fresh(tx))
            extensions.append(dict(origin=original["evidence"][2],value=y,key=key,evidence=desc(tx),
                                   fresh=fresh(tx),projected=tx["hits"][0]))
    rated={x:Fraction()for x in "RCN"};weight=0
    for size,cells in buckets.items():
        n=min(g["n"]for g in cells.values())
        if not n:continue
        weight+=n
        for x in "RCN":rated[x]+=n*Fraction(cells[x]["utility"],cells[x]["n"])
    valid=weight>=2
    stats["common_weight"]=weight;stats["comparable"]=int(valid)
    stats["advantage"]=int(valid and rated["R"]>max(rated["C"],rated["N"]))
    stats["overall_fresh"]=sum(fresh(m)for m in events.values())
    stats["overall_predicted"]=sum(bool(fresh(m)and m["hits"][0])for m in events.values())
    rates={x:str(rated[x]/weight)if weight else None for x in "RCN"}
    return dict(counts=dict(stats),book=books,opportunities=records,buckets=buckets,common_rates=rates,
                extensions=extensions,physical_events=len(events),policy_costs=dict(demand),
                review_costs={t:cuts[t]["effort"]for t in p["blocks"]})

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
             history112=p["history112"],history113=p["history113"],counts=counts,resource=costs,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
