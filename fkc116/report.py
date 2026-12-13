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

    # Complete ledger of actual table-first observations. This only indexes
    # physical receipts; no model induction, applying, simulated choice or
    # recomputation of an alternative action/result is permitted here.
    readouts=p["family_readouts"]
    header=cp["inquiry"]["header"]
    assert not header["acting_transfer"] and header["scheme"]=="pure-sk/observed-structure/1"
    assert header["family_inputs"]==p["family_inputs"] and header["family_first_cut"]==b+4
    assert header["family_readouts"]==readouts and p["first_family_cut"]==b+4
    family={z["period"]:z["transfer_fit"] for z in pages if "transfer_fit" in z}
    assert sorted(family)==p["blocks"]
    first_contact={};born={};ledger=defaultdict(list)
    for j,(f,x,y) in enumerate(cache):
        if first_contact.setdefault(f,j)==j and y is not None and f>=2 and f!=x and f in born:
            i,a,u=born[f]
            if len({f,a,u})==3 and a!=x:ledger[a].append([i,j,f,u,x,y])
        if y is not None:born.setdefault(y,(j,f,x))
    def members(z):
        seen=set();todo=[z]
        while todo:
            op,*children=todo.pop()
            if op=="s":
                path,=children
                seen.add(2 if not path else path[0])
            elif op!="q":todo.extend(children)
        return sorted(seen)
    fits=readouts[:3];summary={}
    for cut,page in family.items():
        through=page["through"];group=page["models"]
        assert cut==page["period"] and through==cuts[cut]["through"]
        assert page["bank"]==doc["periods"][str(cut)][3]
        assert page["previous"]==(None if cut==b+4 else cut-4)
        assert set(group)=={str(a)for a,rows in ledger.items() if rows[0][1]<through}
        counts=Counter()
        for key,entry in group.items():
            rows=entry["rows"]
            assert rows==[r for r in ledger[int(key)] if r[1]<through]
            assert len({r[2]for r in rows})==len({r[3]for r in rows})==len(rows)
            keys={r[1] for r in rows};freq=Counter(r[5]for r in rows)
            assert entry["latest"]==rows[-1][-1] and entry["mode"]==max(freq,key=freq.get)
            counts["records"]+=len(rows);counts["families"]+=1;counts["multi"]+=int(len(rows)>=2)
            for name in fits:
                spec=entry[name];m=spec["learner"]
                assert spec["training"]==len(rows)
                counts[name+"_"+spec["status"]]+=1
                for variant in ("learner","early","unguarded"):
                    part=spec[variant]
                    if part:
                        assert 1<=part["n"]<=32 and len(set(part["pair"]))==2
                        assert set(part["pair"])<=keys
                if not m:continue
                ok,bad,undef=map(set,(m["positive"],m["adverse"],m["undefined"]))
                assert set(m["pair"])<=ok and set(m["support"])<=ok
                assert not (ok&bad or ok&undef or bad&undef)
                assert ok|bad|undef==keys and len(m["support"])>=2
                assert not bad or m["guard"] is not None
                counts["active_"+name]+=1
                if name=="joint":
                    assert m["channels"]==members(m["code"])
                    counts["two_input_assembly"]+=int(m["channels"]==[0,1]and m["assembled"])
        summary[cut]=dict(counts)
    edits={z["period"]:z["edit_fit"]for z in pages if "edit_fit"in z}
    assert sorted(edits)==p["blocks"]
    for k in ("edit_views","bucket_count","edit_window","edit_max_codes","edit_path","acting_edit"):
        assert header[k]==p[k]
    assert not p["acting_edit"] and p["bucket_count"]==2
    edit_views=p["edit_views"]
    def bucket(a):
        return sha256(("origin:"+str(a)).encode("ascii")).digest()[0]&1
    ordered=sorted(([i,j,a,f,u,x,y]for a,h in ledger.items()for i,j,f,u,x,y in h),key=lambda r:r[1])
    def model(cut,fold,name):
        snap=edits.get(cut)
        if not snap:return None
        views=snap["tables"][str(fold)]["views"]
        return views[name if name in edit_views[:4]else "structure"][
                    name if name in ("earliest","bare")else "selected"]
    def identity(q):
        return (q["code"],q["guard"])if q else None
    edit_summary={}
    for cut,fitting in edits.items():
        at=family[cut]
        assert all(fitting[k]==at[k]for k in ("period","through","bank","previous"))
        assert set(fitting["tables"])=={"0","1"}
        summaries=[]
        for k,entry in fitting["tables"].items():
            fold=int(k);batch=entry["rows"];size=len(batch)
            potential=[r for r in ordered if r[1]<at["through"]and bucket(r[2])!=fold]
            assert entry["available"]==len(potential) and batch==potential[-p["edit_window"]:]
            assert size==len({row[3]for row in batch})
            assert set(entry["views"])==set(edit_views[:4])
            adm=(1<<size)-1
            def generating(indices,mask):
                i,j=indices;assert 0<=i<j<size and (mask>>i)&(mask>>j)&1
                assert all(batch[i][c]!=batch[j][c]for c in (2,3,5,6))
            summary=dict(fold=fold,available=len(potential),rows=size,
                    producers=len({z[2]for z in batch}),views={})
            for name,item in entry["views"].items():
                tests=item["candidates"]
                assert len(tests)<=p["edit_max_codes"]
                assert len({digest(r["code"])for r in tests})==len(tests)
                for cand in tests:
                    s,hp,v,dp=cand["code"]
                    assert s in (0,1) and type(v)is int and v>=0 and max(len(hp),len(dp))<=p["edit_path"]
                    assert all(u in(0,1)for u in hp+dp)
                    a,n,o=[int(cand[label],16)for label in ("positive","adverse","unavailable")]
                    assert a|n|o==adm and not (a&n or a&o or n&o)
                    generating(cand["pair"],a)
                assert item["attempts"].get("training_edits",0)==size*len(tests)
                assert all(bool(item[key])==bool(tests)for key in ("earliest","bare"))
                for role in ("earliest","bare","selected"):
                    q=item[role]
                    if not q:continue
                    assert 0<=q["index"]<len(tests)
                    cand=tests[q["index"]]
                    assert q["code"]==cand["code"]
                    supp=int(q["support"],16);conflict=int(q["conflicts"],16)
                    assert not supp&~int(cand["positive"],16)and not conflict&~int(cand["adverse"],16)
                    assert q["right"]==supp.bit_count()and q["wrong"]==conflict.bit_count()
                    assert q["score"]==q["right"]-2*q["wrong"]
                    generating(q["pair"],supp)
                    if q["guard"]is None:
                        assert q["support"]==cand["positive"]and q["conflicts"]==cand["adverse"]
                    else:assert role=="selected"and q["guard"][0]in ("sites","count","input")
                    if role=="selected":assert q["score"]>=2
                    if role=="earliest":assert q["index"]==0
                old=model(cut-4,fold,name);now=item["selected"]
                status=("MAINTAIN"if identity(old)==identity(now)else"REVISE"if old else"PROPOSE")if now else(
                    "WITHHOLD"if old else"UNRESOLVED")
                assert item["status"]==status
                trace=None
                if now:trace=dict(code=now["code"],guard=now["guard"],right=now["right"],wrong=now["wrong"],
                    generating=[batch[i]for i in now["pair"]])
                summary["views"][name]=dict(selected=trace,status=status,candidates=len(tests),cost=item["attempts"])
            summaries.append(summary)
        edit_summary[cut]=summaries
    def embedded(target,tree):
        todo=[tree]
        while todo:
            obj=todo.pop()
            if type(obj)is int:continue
            if obj==target:return True
            todo.extend(obj)
        return False
    rows=[];productions={};comparisons={k:Counter()for k in edit_views+["family_"+s for s in readouts]}
    for (t,ep,j),event in events.items():
        v=event["pre"];f,x=v["pair"];i=v["before"];cut=v["review"]
        cold=f>=2 and f!=x and first_contact.get(f,len(cache))>=i
        origin=born.get(f)
        visible=cold and origin is not None and origin[0]<i
        if visible:_,a,u=origin
        permitted=visible and len({a,u,f})==3 and x!=a
        record=v.get("transfer")
        assert bool(record)==permitted
        stats["cold_contacts"]+=int(cold);stats["cold_with_birth"]+=int(visible)
        assert ("edit"in v)==(permitted and cut!=b)
        if not permitted:continue
        assert record["birth"]==list(origin)
        assert not v["d"][0]and not v["e"][0]
        if cut==b:
            assert record["cut"] is None and set(record)=={"birth","cut"}
            stats["before_first_fit"]+=1
            continue
        assert cut<t<=cut+4 and record["cut"]==cut
        model_info=family[cut];group=model_info["models"].get(str(a))
        n=record["through_examples"]
        assert n==(len(group["rows"])if group else 0)
        assert not group or all(e[2]!=f for e in group["rows"])
        outputs=record["outputs"];states=record["status"]
        assert set(outputs)==set(states)==set(readouts)
        for name,word in outputs.items():
            state=states[name]
            assert state in ("NO_FAMILY","NO_FIT","HISTORY","GUARD","MISSING","OUT_OF_SCOPE","EMIT")
            assert (state=="NO_FAMILY")==bool(group is None)
            assert (state in ("HISTORY","EMIT"))==bool(word)
            if name in ("latest","mode"):
                assert not group or word==names[group[name]]
            elif group:
                if name=="previous":
                    old=family.get(cut-4,{}).get("models",{}).get(str(a))
                    m=old and old["joint"]["learner"]
                elif name in fits:m=group[name]["learner"]
                else:m=group["joint"]["early"if name=="early"else "unguarded"]
                assert (state=="NO_FIT")==bool(not m)
                if state=="GUARD":assert m["guard"]
            if word:assert len(word)==64
        recorded=v["edit"];fold=bucket(a);batch=edits[cut]["tables"][str(fold)]["rows"]
        assert recorded["fold"]==fold and recorded["through"]==len(batch)
        assert all(z[2]!=a and z[3]!=f for z in batch)
        edits_out=recorded["readings"];edits_state=recorded["states"]
        assert set(edits_out)==set(edits_state)==set(edit_views)
        for channel,pred in edits_out.items():
            sel=model(cut-4 if channel=="preceding"else cut,fold,channel)
            location=edits_state[channel]
            assert location in ("NO_FIT","GUARD","MISSING","OUT_OF_SCOPE","EMIT")
            assert (sel is None)==(location=="NO_FIT")
            assert bool(pred)==(location=="EMIT")
            if location=="GUARD":assert sel["guard"]
            if pred:assert len(pred)==64
        sel=model(cut,fold,"structure")
        view=edits[cut]["tables"][str(fold)]["views"]["structure"]
        y=event["answer"]
        measured=physical(event);unseen=measured and y==v["bank"]
        assert y==desc(event)[1] and (not unseen or (y in new and event["row"]==i))
        clean=not (embedded(shapes[f],shapes[u])or embedded(shapes[f],shapes[x]))
        peers=n>=2;eligible=bool(clean and fresh(event));outside=eligible and a>=2
        post=f>=model_info["bank"]
        unseen_x=not any(r[5]==x for r in batch)
        predictions={**edits_out,**{"family_"+k:w for k,w in outputs.items()}}
        locations={**edits_state,**{"family_"+k:w for k,w in states.items()}}
        right=[k for k,w in predictions.items()if w and event["status"]=="ANSWER"and w==event["returned"]]
        transfer=eligible and "structure"in right
        acquired=outside and transfer
        rivals=["history","head","operand","family_joint"]
        specific=acquired and not any(k in right for k in rivals)
        roles=[batch[j]for j in sel["pair"]]if sel else []
        acquired_new=acquired and post
        advancing=bool(acquired and cut>b+4 and view["status"]in ("PROPOSE","REVISE")and
                    "preceding"not in right and any(r[1]>=edits[cut-4]["through"]for r in roles))
        outcome=dict(transfer=transfer,acquired=acquired,specific=specific,
                     new_head=acquired_new,new_input=acquired and unseen_x,increment=advancing)
        for key,val in dict(**outcome,eligible=eligible,eligible_acquired=outside,
                eligible_primitive=eligible and not outside,eligible_new_head=outside and post,
                eligible_new_input=outside and unseen_x,eligible_unseen_both=outside and unseen_x and post,
                eligible_with_siblings=outside and peers,without_embedding=clean,
                eligible_ready=outside and bool(sel),first_readings=True,cold_direct=measured,
                readout_answer=event["status"]=="ANSWER",direct_bank=unseen,direct_nonnested=fresh(event),
                proposal=bool(sel),history_peers=peers,acquired_with_siblings=acquired and peers,
                cold_both=acquired_new and unseen_x,acquired_same_lot=acquired and (t,ep)in assigned,
                conflict=specific and any(predictions[k]for k in rivals),
                beats_earliest=specific and "earliest"not in right,
                beats_bare=specific and "bare"not in right).items():stats[key]+=int(val)
        for k,yhat in predictions.items():
            m=comparisons[k]
            m["state_"+locations[k]]+=1
            m["emitted"]+=int(bool(yhat));m["answered_hit"]+=int(k in right)
            m["direct_emit"]+=int(measured and bool(yhat));m["direct_hits"]+=int(measured and k in right)
            m["first_bank_hit"]+=int(unseen and k in right)
            if eligible:
                m["fresh_total"]+=1;m["fresh_hit"]+=int(k in right)
            if outside:
                m["risk"]+=1
                z="right" if k in right else "wrong"if yhat else"silent"
                m[z]+=1;m["score"]+=1 if z=="right"else -1 if z=="wrong"else 0
        rec=dict(t=t,ep=ep,step=j,cut=cut,pre=event["seal"],physical=desc(event)[:5],
             before=i,bank=v["bank"],birth=record["birth"],lot=assigned.get((t,ep)),siblings=n,
             new_head=post,argument_unseen=unseen_x,disjoint_head=clean,
             direct=measured,new_id=unseen,contained_in=inside.get(y)if unseen else None,
             eligible=eligible,eligible_acquired=outside,fold=fold,fit_size=len(batch),
             readings=predictions,states=locations,hits=right,returned=event["returned"],flags=outcome)
        if transfer:
            rec["support"]=dict(code=sel["code"],guard=sel["guard"],rows=roles,
                    right=sel["right"],wrong=sel["wrong"],status=view["status"])
        rows.append(rec)
        if acquired:
            assert y not in productions
            productions[y]=rec
    extensions=[];reused=set();expanded=set()
    for (t,ep,j),event in events.items():
        if not physical(event):continue
        for val in set(event["pre"]["pair"])&productions.keys():
            root=productions[val]
            if t<=root["t"]:continue
            reused.add(val)
            if fresh(event):expanded.add(val)
            extensions.append(dict(period=t,ep=ep,step=j,origin=root["physical"][2],
                                   value=val,contact=desc(event),extension=fresh(event)))
    assert 0<=stats["eligible_acquired"]<=stats["eligible"]<=stats["direct_nonnested"]<=stats["direct_bank"]<=stats["cold_direct"]
    assert stats["direct_bank"]==sum(e["direct"]and e["physical"][1]==e["bank"]for e in rows)
    assert all(not e["eligible"]or (e["new_id"]and e["contained_in"]is None)for e in rows)
    assert all(v==z["physical"][1]==z["bank"]for v,z in productions.items())
    stats["later_direct"]=len(reused);stats["extension"]=len(expanded)
    stats["acquired_with_time"]=sum(r["t"]<end for r in productions.values())
    stats["advantage"]=int(stats["specific"]>0 and
                   comparisons["structure"]["score"]>max(comparisons[k]["score"]for k in ("history","head","operand","earliest","family_joint")))
    assert all(v["risk"]==stats["eligible_acquired"]and v["fresh_total"]==stats["eligible"]for v in comparisons.values())
    stats["overall_fresh"]=sum(fresh(m)for m in events.values())
    stats["overall_predicted"]=sum(bool(fresh(m)and m["hits"][0])for m in events.values())
    return dict(counts=dict(stats),contacts=rows,readouts={k:dict(v)for k,v in comparisons.items()},
                extensions=extensions,physical_events=len(events),policy_costs=dict(demand),
                edit_summary=edit_summary,review_costs={t:cuts[t]["effort"]for t in p["blocks"]},family_tally=summary,
                family_costs={t:v["effort"]for t,v in family.items()})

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
             history112=p["history112"],history113=p["history113"],history114=p["history114"],history115=p["history115"],counts=counts,resource=costs,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
