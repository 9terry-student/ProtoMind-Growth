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
    arm["family_fits"]=sum(t.get("training_applications",0)for z in pages
            for t in z.get("transfer_fit",{}).get("effort",{}).values())
    arm["family_evaluations"]=sum(v for z in pages for k,v in z["cost"].items()if k.endswith("_evaluations"))
    arm["edit_calculations"]=sum(v for z in pages for k,v in z["cost"].items()if k.endswith("_calculations"))
    for field in ("aligned","alignment_edits","training_edits","tests"):
        arm["edit_"+field]=sum(view["attempts"].get(field,0)for page in pages
                    for part in page.get("edit_fit",{}).get("tables",{}).values()for view in part["views"].values())
    arm["bridge_models"]=sum(q["cost"].get("bridge_models",0)for q in pages)
    arm["bridge_cache_checks"]=sum(q["cost"].get("bridge_cache_checks",0)for q in pages)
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
    # Include all actual first-bank roots, even through active rules.
    new.update(z["answer"]for z in events.values()if z["status"]=="ANSWER" and z["answer"]==z["pre"]["bank"])
    inside=nested(shapes,new)
    def fresh(v):
        return bool(v and v["status"]=="ANSWER"and v["kind"]=="DIRECT"and
            v["answer"]==v["pre"]["bank"]and v["answer"]not in inside and
            v["pre"]["pair"][0]>=2 and len(set(v["pre"]["pair"]))==2)
    # Access receipts and arithmetic. No querying an unchosen action, no
    # application of a past program, no fitting, no rebuilding of the menu.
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
    assigned={};books=[]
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
            assigned[(t,ep)]=lot
            stats["assigned_"+lot]+=1
        assert sorted(left)==page["address_remaining"]
        assert charged==page["cost"].get("address_steps",0)

    # Match the sealed native trace to the exact first contact. No reconstruction
    # of the engine, selected substitutions, alternative policy or programs.
    header=cp["inquiry"]["header"]
    views=p["bridge_views"]
    assert views==header["bridge_views"] and not p["acting_bridge"] and not header["acting_bridge"]
    assert header["family_first_cut"]==p["first_family_cut"]==b
    snapshots={b:doc["initial_snapshot"],**{int(k):v for k,v in doc["snapshots"].items()}}
    initial=doc["initial_snapshot_idx"]
    row_at={(f,x):i for i,(f,x,y) in enumerate(cache)}
    assert len(row_at)==len(cache)
    feedback={}
    for ts,rows in doc["feedback"].items():
        for q in rows:
            assert q["period"]==int(ts)
            k=int(ts),q["fi"],q["ai"]
            assert k not in feedback
            feedback[k]=q
    answers={}
    counts={k:Counter()for k in views+["direct"if k=="learner"else "direct_"+k for k in views]}
    contacts=[];extended=[];handled=set()
    def model(side,cut,f,name,logged):
        version=(b if name=="initial"else cut-4 if name=="previous"else cut)
        method="learner"if name in ("previous","initial")else name
        prior=cuts[version];case=prior["procedures"].get(str(f),{})
        target=case.get(method);status=logged["status"]
        assert status in ("EMIT","BOUNDS","MISSING","GUARD","NO_PROCEDURE")
        assert (logged["answer"]is not None)==(status=="EMIT")
        if logged["answer"]is not None:
            assert len(bytes.fromhex(logged["answer"]))==32
        if target is None:
            assert logged==dict(status="NO_PROCEDURE",answer=None,model=None)
            return
        assert logged["model"]==digest([target["code"],target.get("guard"),target["pair"]])
        roles=target["pair"]
        assert logged["pair"]==roles and status!="NO_PROCEDURE"
        assert len(roles)==(1 if name=="single"else 2) and len(roles)==len(set(roles))
        assert all(0<=i<prior["through"]and cache[i][0]==f and cache[i][2]is not None for i in roles)
        if len(roles)==2:
            assert cache[roles[0]][2]!=cache[roles[1]][2]
        if status=="GUARD":assert target.get("guard")
        return target

    for (t,ep,j),event in events.items():
        root=event["pre"];orig=root["pair"];f,x=orig
        if event["kind"]=="RULE":
            assert "bridge"in event and (t,f,x) in feedback
            handled.add((t,f,x))
        if "bridge"not in event:continue
        bridge=event["bridge"];v=bridge["pre"]
        cut=(t-1)//4*4;lo=root["before"];bank=root["bank"];hi=event["after"]
        assert digest(v)==bridge["seal"] and v["parent"]==event["seal"]
        assert (v["cut"],v["rows"],v["bank"])==(cut,lo,bank)
        assert v["snapshot_index"]==initial+(cut-b)//4
        assert v["trace"]and len(v["trace"])==len(v["refs"])
        for step,ref in zip(v["trace"],v["refs"],strict=True):
            idx=step["law_idx"]
            assert step["direction"]=="fwd"and 0<=idx<len(snapshots[cut])
            assert ref[:2]==[idx,snapshots[cut][idx]]
        for path,left,right,row,y in v["trail"]:
            assert path and set(path)<=set("01") and 0<=left<bank and 0<=right<bank
            if row is None:
                assert y is None and row_at.get((left,right),lo)>=lo
            else:
                assert 0<=row<lo and cache[row]==[left,right,y]
        route=v["class_name"];pair=v["pair"];q=feedback.get((t,f,x))
        resolved=event["kind"]=="RULE"
        assert route in ("OPEN","CHILD_UNAVAILABLE","LEAF","SAME","KNOWN_STOP","KNOWN")
        if resolved:
            assert event["status"]=="ANSWER"and q["resolved_eid"]==event["answer"]
            assert q["snapshot_idx"]==v["snapshot_index"]and all(q[k]==v[k]for k in ("orig","rewritten","trace"))
            assert q["rule_sources"]==sorted(set(r[2]for r in v["refs"]))
        if route in ("OPEN","KNOWN_STOP","KNOWN","SAME"):
            assert len(pair)==2 and all(0<=z<bank for z in pair)
            position=row_at.get(tuple(pair),lo)
            if route.startswith("KNOWN"):
                assert position<lo and (cache[position][2]is None)==(route=="KNOWN_STOP")
            if route=="OPEN":assert position>=lo and orig!=pair
            if route=="SAME":assert orig==pair
        stats["bridges"]+=1;stats["address_"+route]+=1
        stats["bridged_rule"]+=int(resolved)
        if resolved:stats[q["resolution_kind"]]+=1
        if route!="OPEN":
            assert not any(k in v for k in ("direct","via"))
            continue
        stats["exposed"]+=1
        g,u=pair
        assert set(v["direct"])==set(v["via"])==set(views)
        predictions={};body=None
        for side,h in (("direct",f),("via",g)):
            for view in views:
                log=v[side][view]
                a=model(side,cut,h,view,log)
                name=("direct"if view=="learner"else "direct_"+view)if side=="direct"else view
                if name=="learner":body=a
                predictions[name]=log["answer"]
                counts[name]["state_"+log["status"]]+=1
        assert set(predictions)==set(counts)
        result=event["answer"];origin_row=event["row"]
        # A missing value or direct fallback never counts as an answer from
        # the proposed route. Leave its signed forecast visible in the tape.
        if resolved:
            assert q["resolution_kind"]=="uncached_rewrite_exec"
            assert q["rw_intermediate_evals"]==1 and lo+1==origin_row and hi==lo+2
            assert cache[lo]==[g,u,result] and cache[origin_row]==[f,x,result]
            assert result<=bank and q["rw_intermediate_new_bank"]==int(result==bank)
            stats["answered"]+=1
        else:
            assert event["kind"]in ("REWRITE_STOP","FALLBACK","UNEVALUATED")
            stats["not_resolved"]+=1
        newly=bool(resolved and result==bank)
        eligible=bool(newly and result not in inside)
        stats["new_id"]+=int(newly)
        stats["fresh"]+=int(eligible)
        stats["fresh_transformed_nonprimitive"]+=int(eligible and g>=2)
        stats["fresh_ready"]+=int(eligible and body is not None)
        stats["fresh_multiple_steps"]+=int(eligible and len(v["refs"])>1)
        derived=bool(resolved and q["used_derived_or_revised_law"])
        correct=[]
        for name,word in predictions.items():
            ledger=counts[name]
            exact=bool(resolved and word==names[result])
            if exact:correct.append(name)
            ledger["emitted"]+=int(bool(word))
            ledger["answered_emit"]+=int(bool(resolved and word))
            ledger["answered_hits"]+=int(exact)
            ledger["on_known_answer"]+=int(exact and not newly)
            if eligible:
                ledger["risk"]+=1
                ledger["right" if exact else "wrong" if word else "silent"]+=1
                ledger["score"]+=1 if exact else -1 if word else 0
        joint=eligible and "learner"in correct
        beyond=joint and "direct"not in correct
        specific=beyond and "single"not in correct and "early"not in correct
        item=cuts[cut]["procedures"].get(str(g),{})
        supports=None
        if body:
            supports=dict(pair=body["pair"],status=item["status"],code_hash=v["via"]["learner"]["model"],
                          guard=body.get("guard"),n=body["n"],in_scope=len(body["support"]),
                          pair_in_scope=[i in body["support"]for i in body["pair"]],
                          adverse=len(body["adverse"]),assembled=body["assembled"])
        if joint:
            assert supports and len(supports["pair"])==2
            stats["joint_derived_or_revised"]+=int(derived)
            stats["joint_has_assembly"]+=int(body["assembled"])
            stats["joint_both_in_scope"]+=int(all(supports["pair_in_scope"]))
        increment=bool(joint and cut>b and item["status"]in ("PROPOSE","REVISE")and
                       max(body["pair"])>=cuts[cut-4]["through"]and "previous"not in correct)
        flags=dict(joint=joint,beyond=beyond,nonprimitive=beyond and g>=2,
                   specific=specific,opposition=bool(beyond and predictions["direct"]),increment=increment)
        for tag,val in flags.items():stats[tag]+=int(val)
        if beyond:
            assert result not in answers
            answers[result]=(t,origin_row)
        if eligible or joint:
            contacts.append(dict(t=t,ep=ep,step=j,pre=event["seal"],seal=bridge["seal"],
                       cut=cut,physical=[orig,result,origin_row],transformed=[pair,result,lo],bank=bank,
                       laws=v["refs"],derived_or_revised=derived,support=supports,lot=assigned.get((t,ep)),
                       hits=correct,states={k:m["status"]for k,m in v["via"].items()},
                       direct_status=v["direct"]["learner"]["status"],flags=flags))
    assert handled==set(feedback)
    assert stats["exposed"]==stats["answered"]+stats["not_resolved"]
    assert stats["bridged_rule"]==stats["source_RULE"]
    for k,event in events.items():
        if not fresh(event):continue
        for input_id in set(event["pre"]["pair"]):
            if input_id in answers and answers[input_id][0]<k[0]:
                earlier=answers[input_id]
                extended.append(dict(earlier=list(earlier),value=input_id,t=k[0],ep=k[1],step=k[2],
                                     later=desc(event)))
    stats["extension"]=len(extended)
    assert all(m["risk"]==stats["fresh"] and m["right"]+m["wrong"]+m["silent"]==m["risk"]
               and m["right"]-m["wrong"]==m["score"]for m in counts.values())
    stats["advantage"]=int(bool(stats["specific"]) and
                      counts["learner"]["score"]>max(counts[k]["score"]for k in ("direct","single","early")))
    stats["overall_fresh"]=sum(fresh(m)for m in events.values())
    stats["overall_predicted"]=sum(bool(fresh(m)and m["hits"][0])for m in events.values())
    return dict(counts=dict(stats),contacts=contacts,readouts={k:dict(v)for k,v in counts.items()},
                extensions=extended,effort=dict(demand),address_books=books)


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
             history112=p["history112"],history113=p["history113"],history114=p["history114"],history115=p["history115"],history116=p["history116"],counts=counts,resource=costs,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
