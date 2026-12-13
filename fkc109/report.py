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

def digest(entry):return sha256(canon(entry)[:-1]).hexdigest()

def inspect(doc,m,p,seed,origin):
    cp=doc["state"];b=p["boundary"];t=doc["end"]
    assert t==(p["midpoint"]if m=="M"else p["periods"]) and doc["arm"]==m
    assert not doc["restores"] and doc["trajectory"]==cp["inquiry"]["header"]["mode"]=="Z"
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


def token(a):
    if type(a)is int:return str(a)
    if a[0]=="V":return "v"+str(a[1])
    return "("+token(a[0])+","+token(a[1])+")"

def literal(pair):return "==".join(map(token,pair))

def reverse(key):return "==".join(key.split("==")[::-1])

def place(key,page):
    return [j for j,x in enumerate(page["held"])if key in x]

def uses(key,page,start=-1):
    return [[j,rec["child"],rec["source"],rec["parents"]]for j,rec in enumerate(page["receipts"])
            if j>start and key in rec["parents"]]

def structural_link(doc,item,e,boundary,snap):
    cp=doc["state"];mid,end=cp["joint_review"]["pages"][-2:]
    stamp=digest(item);a=e["attempt"];key=a["candidate"]
    tagged=[(i,row)for i,row in enumerate(mid["receipts"])if row["typed"].get("role_receipt")==stamp]
    if a["status"]!="PROVED":
        assert not tagged
        return
    assert len(tagged)==1
    j,r=tagged[0]
    assert key==r["child"]and r["lane"]=="expand"and r["source"]=="refutation_spec"and not r["parents"]
    assert r["typed"]["parent_refuted"]==item["terms"]and r["typed"]["spec_tool_idx"]==a["head"]
    same={key,reverse(key)}
    earlier=[[page["period"],i,row["child"]]for page in cp["joint_review"]["pages"][:-1]
             for i,row in enumerate(page["receipts"])if row["child"]in same and
                 (page["period"]<boundary or i<j)]
    held_before=[[page["period"],u]for page in cp["joint_review"]["pages"][:-2]
                 for u,group in enumerate(page["held"]) if same.intersection(group)]
    later=[]
    for tick,lines in doc["feedback"].items():
        tick=int(tick)
        if tick<=boundary:continue
        for pos,event in enumerate(lines):
            assert event["period"]==tick and event["snapshot_idx"]==(tick-1)//4-1
            for n,v in enumerate(event["trace"]):
                idx=v["law_idx"]
                if snap[idx]!=key:continue
                assert key in mid["held"][0]
                later.append([tick,pos,n,v,event["resolution_kind"],event["fi"],event["ai"],
                                event["resolved_eid"]])
    e.update(ordinal=j,earlier_births=earlier,previously_held=held_before,
             first=not earlier and not held_before,mid=place(key,mid),end=place(key,end),
             immediate=uses(key,mid,j),following=uses(key,end),online=later)
    e["active"]=bool(e["first"]and 0 in e["mid"]and 0 in e["end"])
    e["used"]=bool(e["first"]and e["mid"]and(e["following"] or e["online"]))

def read_events(doc,p,snap):
    cp=doc["state"];rows=cp["app_cache"];ids=cp["actions"][2:]
    pages=cp["inquiry"]["pages"];old=cp["inquiry"]["prior"]["pages"][-4:]
    before=old[0]["search"]["commission"]["survey"]
    survey=pages[0]["search"]["commission"]["survey"]
    boundary=p["midpoint"];s=pages[3]["search"]["qualification"]
    assert s["period"]==boundary and s["boundary"]==pages[3]["rows_before"]
    assert s["origin"]==digest(before)==survey["previous"] and s["survey"]==digest(survey)
    assert len(s["issues"])==min(s["carried"],p["role_docket_limit"])
    older={m["key"]:m for m in before["models"]};new={m["key"]:m for m in survey["models"]}
    assert len({e["key"]for e in s["issues"]})==len(s["issues"])
    assert [e["order"]for e in s["issues"]]==sorted(e["order"]for e in s["issues"])
    left=pages[0]["search"]["instrument"]["review"]
    assert digest(left)==survey["review"]and left["cut"]==p["boundary"]==survey["cut"]
    assert before["cut"]==survey["cut"]-4
    assert all("qualification"not in page["search"]for j,page in enumerate(pages)if j!=3)
    eligible={};actual=[];t=Counter();kept=[];source_pages={v["period"]:v for v in old+pages}
    t.update(dict(carried=s["carried"],issues=len(s["issues"]),current_tests=len(survey["selected"])))
    attempts=doc["attempts"][str(boundary)]
    statuses=Counter()
    for n,issue in enumerate(s["issues"]):
        k=issue["key"];m=new[k];prior=older[k]
        assert m["side"]==prior["side"] and issue["model"]==digest(m)and issue["previous"]==digest(prior)
        assert m["exact"]>m["blind"]and prior["exact"]>prior["blind"]
        assert m["H"]["address"]!=m["C"]["address"] and m["key"]==k
        verify_model(left,m,rows,pages[0]["rows_before"])
        assert sorted(u["role"]for u in issue["cards"])==["C","H"]
        track={u["x"]:u for u in issue["cases"]}
        assert len(track)==len(issue["cases"])
        assert [[u["x"],u["y"],u["reference"]]for u in issue["cases"]if u["training"]]==[
                     v[:3]for v in m["support"]]
        paid={}
        for x,u in track.items():
            aa,bb=u["target_rows"],u["ref_rows"]
            assert aa and all(0<=r<s["boundary"]for r in aa+bb)
            assert rows[aa[-1]][2]==u["y"]
            if u["reference"]is not None and bb:assert rows[bb[-1]][2]==u["reference"]
            rs=set()
            for z,(r,y,stamp)in u["observations"].items():
                h,d=divmod(m[z]["address"],2);rs.add(r)
                assert 0<=r<s["boundary"] and rows[r]==([x,h,y]if d else[h,x,y])
                if stamp:
                    t0,j,i,t1,l,i2,link=stamp
                    assert t0<t1<boundary and i==r<i2==aa[-1]
                    start=source_pages[t0];stop=source_pages[t1]
                    a=start["plans"][j];b=stop["plans"][l];pr=start["trials"][j];ck=stop["trials"][l]
                    assert a["probe"]["link"]==link==b["test"]["link"] and a["probe"]["role"]==z
                    assert b["proposal"]==k and b["conditional"]["value"]==x
                    assert pr["status"]=="PROBE_OBSERVATION"and pr["before"]<=r<pr["after"]
                    assert ck["status"]in SIGNED and ck["before"]<=i2<ck["after"]
                    assert a["pair"]==rows[r][:2] and b["pair"]==rows[i2][:2]
                    assert pr["answer"]==y==b["test"]["forecast"][z] and ck["answer"]==u["y"]
                    paid[x,z]=stamp
            assert u["common"]==(u["reference"]is not None and len(rs)==2 and not rs.intersection(aa+bb))
            if u["training"]:assert u["common"]
        group=[]
        t["common_inputs"]+=sum(u["common"]for u in track.values())
        t["matched_carry_inputs"]+=len(m["domain"])
        for card in issue["cards"]:
            z=card["role"];st=card["status"];pin=digest(card)
            assert m[z]["address"]==prior[z]["address"]==card["address"]
            assert literal(card["terms"])==card["claim"] and card["terms"][1]==m[z]["expression"]
            assert token(card["terms"][0])==k.split("==")[m["side"]]
            assert card["key"]==k and card["model"]==issue["model"] and card["previous"]==issue["previous"]
            assert card["case_hash"]==digest(issue["cases"])
            good=[x for x,u in track.items()if u["common"]and u["observations"][z][1]==u["y"]]
            bad=[x for x,u in track.items()if z in u["observations"]and u["observations"][z][1]!=u["y"]]
            fix=[x for x in good if track[x]["reference"]!=track[x]["y"]]
            assert [good,bad,fix]==[card["support"],card["negative"],card["corrections"]]
            statuses[st]+=1;t[z+"_"+st]+=1
            e=dict(question=k,role=z,issue=n,claim=card["claim"],address=card["address"],
                   pin=pin,model=card["model"],original_matches=len(m["domain"]),
                   positive=len(good),negative=len(bad),corrections=len(fix),
                   status=st,heads=len(card["menu"]),legal=sum(q[-1]for q in card["menu"]))
            group.append(e)
            if st!="PROPOSED":
                assert card["chosen"]is None and not e["legal"]
                continue
            t["eligible"]+=1;t[z+"_legal"]+=e["legal"]
            chosen=card["chosen"];f=chosen["head"]
            xset={x for x,a,r in chosen["images"]}
            assert len(xset)==len(chosen["images"])>=2 and set(good)>=xset and not xset.intersection(bad)
            assert bad and xset.intersection(fix)==set(chosen["corrected"])and chosen["corrected"]
            assert card["claim"]not in (k,reverse(k))and card["terms"][0]!=card["terms"][1]
            assert [u for u in card["menu"]if u[0]==f]==[[f,0,len(xset),len(chosen["corrected"]),chosen["distinct"],True]]
            assert len({track[x]["y"]for x in xset})==chosen["distinct"]
            for x,a,r in chosen["images"]:
                assert 0<=r<s["boundary"] and rows[r]==[ids[f],a,x]
            # Inspect recorded preimages of the chosen head for known conflicts.
            assert not any(v in bad for h,a,v in rows[:s["boundary"]]if h==ids[f])
            e.update(chosen=chosen,positive_rows=[track[x]for x in sorted(xset)],
                witness_negative=track[bad[0]],probe_links=[[x,"support"if x in xset else"contradiction",v]
                    for (x,who),v in paid.items()if who==z and (x in xset or x in bad)])
            eligible[pin]=e
            matches=[i for i,v in enumerate(attempts)if v["receipt"]==pin]
            assert len(matches)==1
            a=attempts[matches[0]]
            assert a["parent"]==card["claim"]and a["head"]==chosen["head"]
            e.update(attempt=a,attempt_index=matches[0])
            actual.append(matches[0])
            t["status_"+a["status"]]+=1;t[z+"_status_"+a["status"]]+=1
            structural_link(doc,card,e,boundary,snap)
            if not e.get("first"):continue
            t["repair"]+=1;t[z+"_first"]+=1
            t["varied"]+=int(chosen["distinct"]>=2)
            t["probed"]+=bool(e["probe_links"])
            t["new_probed"]+=any(v[3]>p["boundary"]for _,_,v in e["probe_links"])
            t["active"]+=e["active"];t["used"]+=e["used"]
            t["online"]+=bool(e["online"]);t["parent"]+=bool(e["following"])
        if all("attempt"in r for r in group):
            t["matched"]+=1
            t["same_head"]+=int(group[0]["chosen"]["head"]==group[1]["chosen"]["head"])
            for r in group:t[r["role"]+"_paired_first"]+=bool(r.get("first"))
        kept.extend(group)
    assert dict(statuses)==s["counts"]and len(actual)==len(eligible)==t["eligible"]
    assert actual==list(range(len(attempts)-len(actual),len(attempts)))
    assert not any(y["receipt"]in eligible for y in doc["attempts"][str(p["periods"])])
    all_tags=[r["typed"]["role_receipt"]for review in cp["joint_review"]["pages"][-2:]
                      for r in review["receipts"]if "role_receipt"in r["typed"]]
    assert sorted(all_tags)==sorted(pin for pin,e in eligible.items()if e["attempt"]["status"]=="PROVED")
    return kept,dict(period=s["period"],boundary=s["boundary"],prior=s["origin"],opening=s["survey"],
                 learner_counts=s["counts"],exposure={k:len(doc["attempts"][str(k)])for k in p["blocks"]}),dict(t)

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
            assert s["online_law_snapshot"]["period"]==limit
            snap=[literal((r["lhs"],r["rhs"]))for r in s["online_law_snapshot"]["laws"]]
            del z,s
            gc.collect()
        else:
            assert m=="Z"and z["prior_checkpoint"]==mid and initial==z["begin"]and s["config"]["periods"]==r
            assert all(z["ticks"][k]==stamps[k]for k in stamps)and z["periods"][str(limit+1)][::2]==sizes
            assert digest(s["inquiry"]["pages"][3])==cuts["M"]["notebook_head"]
            assert digest(s["app_cache"][:sizes[0]])==prefix[0]and digest(s["id_key"][:sizes[1]])==prefix[1]
    events,surveys,counts=read_events(z,p,snap)
    first=z["periods"][str(p["boundary"]+1)]
    resource_used=dict(z["resource"],reviews=len(z["ticks"]),restores=0,physical_rows=len(s["app_cache"])-first[0],
            bank_growth=len(s["id_key"])-first[2],proposed=sum(len(q["plans"])for q in s["inquiry"]["pages"]))
    out=dict(cohort=c,seed=seed,history105=p["history105"][str(seed)],status="ORIGINAL_LOG_CHECKED",
             reproduced=False,trajectory="Z",binding=raw,terminal=cuts,source=origin,steps=z["periods"],
             surveys=surveys,events=events,counts=counts,resource=resource_used,midpoint_cumulative=times,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
