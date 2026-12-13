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
def unordered(key):return tuple(sorted(key.split("==")))
def active(key,f):return key in f["held"][0]
def pick(t,s):return t["hidden"]if s<0 else dict(t["delta"]).get(s,t["default"])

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
             table_cells=sum(z["cost"].get("table_cells",0)for z in pages),
             table_weights=sum(z["cost"].get("table_weights",0)for z in pages))
    return term,arm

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

def survey(doc,p):
    b=p["boundary"];end=p["periods"];m=doc["arm"]
    cp=doc["state"];cache=cp["app_cache"];keys=cp["id_key"];actions=cp["actions"]
    pages=cp["inquiry"]["pages"];cuts={v["period"]:v for v in cp["joint_review"]["pages"]}
    starts={};opportunities=Counter();counts=Counter({k:0 for k in ("open","contact","conditional",
        "changed","experience","formation","use","benefit")})
    direct={};children={};previous={};contacts=[];coverage=[];chronology=[]
    cross={};feedback={};online=defaultdict(list);roots={}
    fresh,later=history(cp,b)
    for tick,lines in doc["feedback"].items():
        t=int(tick);parent=(t-1)//4*4
        for i,r in enumerate(lines):
            assert r["period"]==t and r["snapshot_idx"]==(t-1)//4-1
            key=(t,r["fi"],r["ai"])
            assert key not in feedback and r["trace"]
            feedback[key]=r
            single=r["resolution_kind"]=="cached_shortcut" and len(r["trace"])==1 and not r["trace"][0]["path"]
            if single:roots[key]=None
            if parent==b:continue
            for pos,v in enumerate(r["trace"]):
                idx=v["law_idx"];k=doc["snapshots"][str(parent)][idx]
                online[k].append([t,i,pos,v,r["resolution_kind"],r["fi"],r["ai"],r["resolved_eid"]])
                if single:roots[key]=k
    def actual_next(z,cur,e):
        if "act"not in e:return
        q=e["pre"];a=e["act"];ep=q["ep"];s=q["step"]
        if a and e["follow"]!=[a,0]:return
        c=cur.get((ep,s+(2 if a else 1)))
        if not c or c["kind"]!="DIRECT"or c["status"]!="ANSWER":return
        u=c["pre"]["pair"];y=e["answer"]
        assert u==[y,actions[a-1]]if a else u[1]==y
        assert c["row"]>e["row"]
        return [z["period"],ep,c["pre"]["step"],c["row"],u,c["answer"],c["answer"]>=c["pre"]["bank"]]
    for z in pages:
        t=z["period"];lo,hi,n,r=doc["periods"][str(t)]
        events=z["decisions"];last=lo;answered=0
        cur={(e["pre"]["ep"],e["pre"]["step"]):e for e in events}
        assert len(cur)==len(events)and list(cur)==sorted(cur)
        for e in events:
            q=e["pre"];table=q["table"];fi,ai=q["pair"];y=e["answer"];row=e["row"]
            assert digest(q)==e["seal"] and q["before"]==last<=e["after"]<=hi
            last=e["after"];assert max(fi,ai)<q["bank"]<=r
            a,d,li,mi=q["alternatives"];ar,dr,h=q["reference_rows"]
            assert (a is None)==(d is None)==(h==0)
            if a is not None:
                assert max(ar,dr)<q["before"] and [cache[ar][0],cache[ar][2],cache[dr][0],cache[dr][2]]==[fi,a,fi,d]
                assert a<q["bank"]and d<q["bank"] and 0<=li<168 and 0<=mi<168
            else:assert ar is dr is None and li==mi==-1
            for lit,src,sup,thr,side,bindings,pred,path,born,sig in q["contacts"]:
                assert 0<sup<thr and (born is None or b<born<t)
                if born is not None:assert starts[lit]==born
                assert side in (0,1) and bindings and 0<=pred<q["bank"] and 0<=sig<168
                assert all(0<=j<q["before"] for j in path)
                assert cache[path[-1]][2]==pred if path else pred in actions[2:]
            if q["contacts"]:opportunities["any_pending_encounter"]+=1
            if table is not None:
                assert table["kind"] in ("learned","explore") and len(dict(table["delta"]))==len(table["delta"])
                assert all(0<=k<168 and table["lo"]<=v<=len(actions)for k,v in table["delta"])
                assert all(table["lo"]<=table[k]<=len(actions)for k in ("default","hidden"))
                opportunities["precommitted"]+=1
            if e["status"]!="ANSWER":
                assert e["status"]in ("NONE","STOP")and y is None and "act"not in e
                if e["status"]=="NONE":assert q["before"]<=row<last and cache[row]==[fi,ai,None]
                opportunities[e["status"]]+=1
                continue
            assert q["before"]<=row<last and cache[row]==[fi,ai,y] and 0<=y<r
            answered+=1
            here=(t,fi,ai);hit=feedback.get(here)
            assert bool(hit)==(e["kind"]=="RULE")
            if hit:assert hit["resolved_eid"]==y
            cert=digest([keys[fi],keys[ai]])
            assert cert not in cross
            cat="ROOT" if here in roots else e["kind"]
            cross[cert]=[digest(keys[y]),cat,t,row,roots.get(here)]
            src=e["signature"];idx=ARMS.index(m)
            assert 0<=src<168 and e["view"]==[src,-1,li,mi][idx]
            if table is not None:
                assert e["menu"]==[pick(table,x)for x in [src,-1,li,mi]]
                assert e["act"]==e["menu"][idx]==e["follow"][0]
            else:assert "act"not in e
            if e["kind"]!="DIRECT":
                opportunities[cat]+=1
                continue
            direct[row]=(t,fi,ai,y)
            opportunities["direct"]+=1
            opportunities["new_return"]+=int(y>=q["bank"])
            if q["contacts"]:opportunities["any_pending_direct"]+=1
            changed=False;further=None
            if table is not None:
                opportunities["direct_choice"]+=1
                if table["delta"]:opportunities["variable_table"]+=1
                menu=e["menu"];changed=menu[0]not in menu[1:]
                for j,k in enumerate(ARMS[1:]):
                    opportunities["same_state_diff_"+k]+=int(menu[0]!=menu[j+1])
                if changed:
                    opportunities["same_state_diff_all"]+=1
                    if a is not None:opportunities["diff_all_with_refs"]+=1
                    if m=="O":
                        further=actual_next(z,cur,e)
                        if further:
                            opportunities["unprompted_follow"]+=1
                            opportunities["unprompted_follow_new"]+=int(further[-1])
                            previous[further[3]]=row
            hits=[x for x in q["contacts"]if x[8] is not None]
            if not hits:continue
            counts["contact"]+=1
            shifts=[];matches=[]
            for x in hits:
                if y==x[6]:matches.append(x[0])
                if table is not None and e["menu"][0]!=pick(table,x[9]):
                    assert x[6]!=y
                    shifts.append([x[0],pick(table,x[9])])
            counts["conditional"]+=int(bool(shifts))
            if table is not None:opportunities["contact_choice"]+=1
            if matches:opportunities["contact_match"]+=1
            strong=bool(shifts and changed and m=="O")
            if strong:
                counts["changed"]+=1
                if a is not None:opportunities["changed_with_refs"]+=1
            pay=further if strong else None
            if pay:
                counts["experience"]+=1
                children[pay[3]]=[row,[k for k,_ in shifts]]
            contacts.append(dict(period=t,row=row,pair=q["pair"],episode=q["ep"],step=q["step"],tree=q["tree"],
                seal=e["seal"],before=q["before"],answer=y,signature=src,mode=m,entries=hits,agreements=matches,
                actual_action=e.get("act"),menu=e.get("menu"),alternatives=q["alternatives"],ref=q["reference_rows"],
                conditional=shifts,changed=strong,experience=pay))
        assert last==hi
        assert answered==sum(e["status"]=="ANSWER"for e in events)
        chronology.append([t,len(events),answered,z["live"]])
        if t%4==0:
            v=z["review"];example=None;number=0
            for k,src,amount,limit,witness in v["entered"]:
                assert 0<amount<limit and witness
                if k in starts:continue
                if example is None:example=[k,src,amount,limit,witness]
                starts[k]=t;number+=1
            coverage.append([t,number,v["next_open"],example])
            if t<end:counts["open"]+=number
            else:opportunities["open_terminal_only"]+=number
    assert len(feedback)==sum(k[1] in ("ROOT","RULE") for k in cross.values())
    genealogies=[];legal=set();illustrations=[]
    scans={z["period"]:z["review"]for z in pages if "review"in z}
    for (t,i),rec in fresh.items():
        k=rec["child"];f=cuts[t];u=scans[t]
        a=active(k,f);last_active=active(k,cuts[end])
        by_child=[e for e in later[k]if e[0]>t]
        by_execution=[e for e in online[k]if e[0]>t]
        reused=bool(by_child or by_execution)
        opportunities["first_syntax"]+=1
        opportunities["first_joint"]+=int(len(rec["parents"])>1)
        opportunities["first_active"]+=int(a)
        opportunities["first_terminal"]+=int(last_active)
        opportunities["first_used"]+=int(reused)
        opportunities["first_online"]+=int(bool(by_execution))
        opportunities["first_as_parent"]+=int(bool(by_child))
        if rec["lane"]!="extract"or rec["source"]=="iter_lift"or not a:continue
        gks=dict(u["grounds"]);typed=rec["typed"]
        roles=typed["threshold_roles"];n=typed["support"]
        threshold=u["thresholds"][rec["source"]]
        assert len(roles)==n and n>=threshold
        for g in sorted({g for _,z in roles for g in z}):
            rows=gks.get(g,[])
            if len(rows)!=1:continue
            row=rows[0]
            if row not in direct or not (t-4<direct[row][0]<=t):continue
            lost=[j for j,(_,z)in enumerate(roles)if g in z]
            if n-len(lost)>=threshold:continue
            approaches=children.get(row)
            selected=[]if approaches is None else [q for q in approaches[1]if unordered(q)!=unordered(k)]
            point=dict(period=t,ordinal=i,law=k,source=rec["source"],row=row,pair_answer=direct[row][1:],
                       cause=previous.get(row),ground=g,support=n,threshold=threshold,lost_roles=lost,
                       terminal=last_active,first_parent_use=by_child[:1],first_online=by_execution[:1],
                       related_to=selected)
            opportunities["marginal_rows"]+=1
            if row in previous:
                opportunities["unprompted_marginal"]+=1
                opportunities["unprompted_used"]+=int(reused)
            if selected:
                assert approaches[0]==previous[row]
                counts["formation"]+=1;counts["use"]+=int(reused)
                legal.add(k);genealogies.append(point)
            if len(illustrations)<3 or row in previous:illustrations.append(point)
    return (dict(counts=dict(counts),opportunities=dict(opportunities),births=coverage,chronology=chronology,
                 links=genealogies,contacts=contacts,descriptive_marginals=illustrations),cross,legal)

def align(arms):
    o,trials=arms["O"];scopes={};both=set(o)
    for m in ARMS[1:]:
        control=arms[m][0];common=o.keys()&control.keys();both.intersection_update(control)
        same=win=loss=mismatch=0
        for h in common:
            a,y=o[h],control[h]
            if a[0]!=y[0]:
                mismatch+=1;continue
            same+=1
            win+=int(a[1]=="ROOT"and y[1]=="DIRECT")
            loss+=int(y[1]=="ROOT"and a[1]=="DIRECT")
        scopes[m]=dict(common=same,win=win,loss=loss,inconsistent=mismatch)
    named=[]
    for h in sorted(both):
        who=o[h]
        if who[1]!="ROOT"or who[-1]not in trials:continue
        lines={m:arms[m][0][h]for m in ARMS}
        if all(lines[m][0]==who[0]and lines[m][1]=="DIRECT"for m in ARMS[1:]):
            named.append([h,lines])
    win=all(v["win"]>v["loss"] and not v["inconsistent"]for v in scopes.values())
    return dict(common_all=len(both),comparisons=scopes,credited=named,net_positive=win,
                benefit=int(bool(named)and win))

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
        if m=="O":initial=doc["begin"]
        else:assert initial==doc["begin"]
        reads[m],observed,laws=survey(doc,p)
        data[m]=observed,laws;timing[m]=doc["periods"]
        del doc
        gc.collect()
    matches=align(data);counts=reads["O"]["counts"];counts["benefit"]=matches["benefit"]
    assert not counts["benefit"]or counts["use"]
    out=dict(cohort=c,seed=seed,history105=p["history105"][str(seed)],status="ORIGINAL_LOG_CHECKED",
             reproduced=False,arms=list(ARMS),binding=raw,terminal=cuts,source=origin,steps=timing,
             histories=reads,aligned=matches,counts=counts,resource=costs,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
