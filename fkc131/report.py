"""Arithmetic, identity, and chronology of sealed original trajectories only.
No policy call, refit, theorem proving, alternate execution or actor reconstruction.
"""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json,gzip,gc,time,sys,resource
from .pack import canon,card
from .source import ARMS,plan_for,input_info,source,inputs
from .carry_log import audit as audit_carry
from .texture import audit_texture, _occurrences
from .bottom import audit as bottom_audit
from .first_slot import summarize
from .sustain import audit as sustained
from .progress import score as progress_score,TESTS
from .domain_log import audit as domain_audit
from .transfer_readout import score as domain_score,TESTS as DOMAIN_TESTS
from .earned_readout import score as earned_score,TESTS as EARNED_TESTS
from .endorsement_log import audit as audit_endorsement
from .twice_log import audit as audit_twice
from .twice_readout import score as score_twice,TESTS as TWICE_TESTS
from .review_use import audit_revision
from .fragments import trace
from .preimages import inventory as part_inventory
from .material import count as part_count
from .capacity import check
from .retention import HOME
from .archive import put_atomic

def digest(entry):return sha256(canon(entry)[:-1]).hexdigest()
def inspect(doc,m,p,seed,origin,past):
    cp=doc["state"];b=p["boundary"];t=doc["end"]
    assert t==p["periods"] and doc["arm"]==m
    assert not doc["restores"] and cp["inquiry"]["header"]["mode"]==m
    assert doc["seed"]==cp["config"]["seed"]==seed and cp["completed_periods"]==t
    assert cp["config"]["periods"]==t and len(cp["actions"]) in (38,39)
    assert doc["original"]==origin["state_digest"]==cp["inquiry"]["header"]["anchor"]
    assert cp["inquiry"]["prior"]["tip"]==origin["notebook_head"]
    book=cp["inquiry"];h=book["header"]
    assert digest({k:v for k,v in book.items()if k!="seal"})==book["seal"]
    assert cp["core_version"]=="1.9.0+joint.twice"and h["scheme"]=="pure-sk/twice/1"
    assert h["acting_twice"] is p["acting_twice"] is False
    assert h["twice_volume_limit"]==p["twice_volume_limit"]==4000000
    assert h["twice_labels"]==p["twice_labels"]==["G1","E1","P1","X1","G2","E2","P2","X2","SKIP","HEAD"]
    assert h["endorsement_lots"]==p["endorsement_lots"]==["scope","novelty","ordinary"]
    assert h["acting_domain"] is p["acting_domain"] is p["first_assignment_only"] is True
    assert h["earned_mass"]==p["earned_mass"]==1 and p["standardized_min"]==2
    assert h["endorsement_volume_limit"]==p["endorsement_volume_limit"]==4000000
    assert h["working_lots"]==p["working_lots"]==["A","C","N","U"]
    assert h["first_slot_only"] is p["first_slot_only"] is True
    assert h["bottom_lots"]==p["bottom_lots"]==["U","N"]
    assert h["working_code"]==p["working_code"]==-1 and h["register_cost"]==p["register_cost"]==1
    assert h["carry_limit"]==p["carry_limit"]==8192
    card0=inputs(p["cohort"])[str(seed)]
    assert book["prior"]==card0["parent_ledger_ref"] and book["prior"]["type"]==p["parent_reference"]
    assert h["prior_seal"]==past["seal"]==book["prior"]["seal"]
    old=past["pages"][-1]["review"]
    assert h["frontier"]==dict(period=b,through=old["through"],procedures={
        f:{"learner":{a:case["learner"][a]for a in ("code","n","guard")}}
        for f,case in old["procedures"].items()if case["learner"]})
    assert p["reference"]==b-8 and past["header"]["start"]==b-8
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
             domain_fits=sum(e.get("training_applications",0) for z in pages if "domain" in z for e in z["domain"]["effort"].values()),
             qualification_calls=sum(z["domain"]["effort"]["Q"].get("qual_G_calls",0) for z in pages if "domain" in z),
             qualification_weight=sum(z["domain"]["effort"]["Q"].get("qual_G_weight",0) for z in pages if "domain" in z),
             qualification_attempts=sum(len(z["domain"]["proof"]) for z in pages if "domain" in z),
             domain_calls=sum(sum(v for k,v in z["cost"].items()if k.startswith("domain_")and k.endswith("_calls"))for z in pages),
             domain_weight=sum(sum(v for k,v in z["cost"].items()if k.startswith("domain_")and k.endswith("_weight"))for z in pages),
             twice_calls=sum(sum(v for k,v in z["cost"].items()if k.startswith("twice_")and k.endswith("_calls"))for z in pages),
             twice_weight=sum(sum(v for k,v in z["cost"].items()if k.startswith("twice_")and k.endswith("_weight"))for z in pages),
             twice_bytes=sum(len(canon(e["pre"]["twice"]))-1 for z in pages for e in z["decisions"] if "twice" in e["pre"]),
             model_inferences=sum(sum(v for k,v in z["cost"].items() if k.endswith("_calls")) for z in pages))
    # Count G projections whether or not they led to an assignment.
    for q in pages:
        if "domain" in q:opening=q["domain"]
        counts=q["cost"];en=counts.get("endorse_calls",0);pr=opening["G"]
        assert 0<=len(q["endorsements"])<=en<=counts.get("endorse_contests",0)<=counts.get("endorse_mixtures",0)
        assert counts.get("endorse_weight",0)==en*(pr["n"] if pr else 0) and (pr or not en)
        assert counts.get("endorse_offers",0)==len(q["endorsements"])
        assert counts.get("endorse_cost_bytes",0)==sum(len(canon(e))-1 for e in q["endorsements"])
    for label in ("endorse_calls","endorse_weight","endorse_mixtures","endorse_offers","endorse_cost_bytes"):
        arm[label]=sum(q["cost"].get(label,0) for q in pages)
    assert arm["endorse_calls"]>=arm["endorse_offers"]==sum(len(q["endorsements"])for q in pages)
    assert arm["endorse_cost_bytes"]==sum(len(canon(z))-1 for q in pages for z in q["endorsements"])<=4000000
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


def audit_plans(doc,p,pages,cache,cuts,events,tickets,assigned,by_ep,row_at,demand,program,physical,fresh,desc,choice):
    # The ledger, never an implementation of the actor. No candidate is
    # generated, matched, applied or fitted here. Commitments, paid positions,
    # subsequent returns and recorded review membership are joined by identity.
    seed=doc["seed"];end=p["periods"];b=p["boundary"]
    header=doc["state"]["inquiry"]["header"];steps=len(doc["state"]["actions"])
    assert header["intent_lots"]==p["intent_lots"]==["Q","P","B"]
    assert header["first_plan_cut"]==p["first_plan_cut"]==b
    assert header["intent_limit"]==p["intent_limit"]==1<<23
    stats=Counter({name:0 for name in ["reachable","matched","chosen","investigation","discretionary","distinction","correction","development","advantage"]})
    reports=[];ledger=[];probe_keys=set();pairs=set();focal=set()
    def decision(tag,*fields):
        data=":".join([tag,str(seed),*map(str,fields)])
        return int.from_bytes(sha256(data.encode("ascii")).digest()[:8],"big")
    def recorded(route,root,size,cutrow):
        assert len(route)==size and size in (1,3,5,7)
        stack=[]
        for a,v,r in route:
            if a:assert 1<=a<=steps and choice(a)==v and r is None
            else:
                x=stack.pop();f=stack.pop()
                assert 0<=r<cutrow and cache[r]==[f,x,v] and v is not None
            stack.append(v)
        assert stack==[root]
    for page in pages:
        t=page["period"];cut=page["cut"]
        if t==cut+1:
            block=page["intent_book"];v=block["pre"];ops=v["options"];at=v["through"]
            assert digest(v)==block["seal"] and v["branches"]==header["branches"]
            assert cut==v["cut"] and at==page["rows_before"]==cuts[cut]["through"]
            assert v["bank"]==page["bank_before"] and v["limit"]==p["intent_limit"]
            counts=Counter(v["counts"]);types=Counter()
            assert len(v["stream"])==64 and len(ops)==counts["plan_options"]
            assert counts["plan_visited"]+counts["plan_unvisited"]==counts["plan_heads"]*v["bank"]
            assert counts["plan_visited"]==min(counts["plan_heads"]*v["bank"],v["limit"])
            rivals=sorted(int(h)for h,c in cuts[cut]["procedures"].items()if c.get("rival")and int(h)>=2)
            assert len(rivals)==counts["plan_heads"]
            assert [a["f"]for a in v["families"]]==rivals[:len(v["families"])]
            spans={};sum_terms=0
            for family in v["families"]:
                f=family["f"];g=family["counts"];spans[f]=family["width"]
                assert spans[f] in (0,1,3,5,7)
                assert len(family["isolated"])==g.get("isolated",0)
                assert len(family["remote"])<=min(g.get("far_dispute",0),2)
                if g.get("near_dispute"):
                    assert spans[f]>0
                    program(cut,f,"learner");program(cut,f,"rival")
                    stats["disputing_head_cuts"]+=1
                types.update(g)
                sum_terms+=sum(val for key,val in g.items()if key!="isolated")
            assert sum_terms==counts["plan_visited"]
            assert all(counts["plan_"+k]==num for k,num in types.items())
            assert all(page["cost"].get(k,0)==num for k,num in counts.items())
            assert sum(option["conflicts"]for option in ops)+types["isolated"]==types["near_dispute"]
            stats["reachable"]+=types["near_dispute"];stats["matched"]+=len(ops)
            stats["remote"]+=types["far_dispute"];stats["unvisited"]+=counts["plan_unvisited"]
            stats["scanned_heads"]+=len(v["families"])
            stats["heads_with_path"]+=counts["plan_heads_with_path"]
            for kind in ("near","far"):
                for state in ("disjoint","missing","bound","agree","dispute"):
                    tag=kind+"_"+state;stats[tag]+=types[tag]
            stats["plan_calls"]+=counts["plan_calls"]
            costed=set()
            for op in ops:
                f=op["f"];w=op["width"];key=(f,w)
                assert key not in costed and spans[f]+w+1<=p["horizon"]
                recorded(op["route"],f,spans[f],at);costed.add(key)
                assert 1<=op["conflicts"]<=op["pool"] and 2<=op["pool"]
                assert op["rank"]==decision("focal",cut,f,w)%op["conflicts"]
                i=op["Q"]["rank"];j=decision("peer",cut,f,w)%(op["pool"]-1)
                assert 0<=i<op["pool"] and op["P"]["rank"]==j+int(j>=i)
                assert op["Q"]["state"]=="dispute" and op["Q"]["x"]!=op["P"]["x"]
                for side in ("Q","P"):
                    a=op[side];x=a["x"];k=a["forecast"]
                    assert 0<=x<v["bank"]and f!=x and row_at.get((f,x),len(cache))>=at
                    recorded(a["route"],x,w,at)
                    assert (k is not None)==(a["state"]=="dispute")
                    if k:assert len(k)==2 and k[0]!=k[1] and all(len(h)==64 for h in k)
                stats["peer_"+op["P"]["state"]]+=1
                target=(f,op["Q"]["x"]);pairs.add(target);focal.add(f)
            ledger.append(dict(cut=cut,seal=block["seal"],survey=v["stream"],
                    counts=dict(counts),options=ops))
            left=list(range(len(ops)))
        else:assert "intent_book"not in page
        lo=page["rows_before"];hi=doc["periods"][str(t)][1]
        stale=defaultdict(list);admitted={};charged=0
        for ep,i,now,roots in page["expired"]:
            assert roots and lo<=now<=hi and 1<=ep<=len(page["turns"])
            o=ops[i]
            assert roots==[s for s in ("Q","P")if row_at.get((o["f"],o[s]["x"]),len(cache))<now]
            stale[ep].append(i);stats["expired"]+=1
        for ticket in page["intents"]:
            pr=ticket["pre"];ep=pr["episode"]
            assert 1<=ep<=len(page["turns"]) and ep not in admitted
            assert digest(pr)==ticket["seal"] and pr["cut"]==cut and pr["book"]==block["seal"]
            assert lo<=pr["before"]<=hi and (t,ep)not in assigned
            admitted[ep]=ticket
        for ep in sorted(set(stale)|set(admitted)):
            assert (t,ep)not in assigned
            for i in stale[ep]:left.remove(i)
            if ep not in admitted:continue
            ticket=admitted[ep];pr=ticket["pre"]
            lot=pr["lot"];i=pr["number"];o=ops[i];f=o["f"]
            assert pr["offered"]==len(left) and pr["rank"]==decision("admit",t,ep)%(steps+len(left))
            assert left.pop(pr["rank"])==i and lot==p["intent_lots"][decision("intent",t,ep)%3]
            assert 1<=pr["ordinary"]<=steps
            assert all(row_at.get((f,o[s]["x"]),len(cache))>=pr["before"]for s in ("Q","P"))
            route=page["turns"][ep-1];rows=by_ep[t,ep]
            delta=[x-y for x,y in zip(ticket["end_paid"],pr["paid"],strict=True)]
            assert len(delta)==4 and min(delta)>=0 and delta[-1]==len(route)
            changed=choice(route[0])!=choice(pr["ordinary"])
            inc=cuts[cut+4]["procedures"][str(f)]
            challenges=[desc(m)for _,m in rows if physical(m) and m["pre"]["pair"][0]==f
                        and m["row"]in inc["incumbent_objections"]]
            stats["n_"+lot]+=1;stats["moved_"+lot]+=int(changed)
            stats["episode_correction_"+lot]+=int(bool(challenges))
            stats["episode_fresh_"+lot]+=int(any(fresh(m)for _,m in rows))
            stats["episode_direct_"+lot]+=int(any(physical(m)for _,m in rows))
            stats["episode_steps_"+lot]+=len(route)
            stats["episode_allocs_"+lot]+=sum(delta[:2])
            rec=dict(t=t,ep=ep,cut=cut,lot=lot,number=i,seal=ticket["seal"],f=f,
                     ordinary=pr["ordinary"],route=route,changed=changed,paid=delta,
                     objections=challenges,inside=[desc(m)for _,m in rows])
            reports.append(rec)
            if lot=="B":
                assert route[0]==pr["ordinary"]and "arrival"not in ticket
                continue
            target=o[lot];x=target["x"];path=o["route"]+target["route"];n=len(path)
            assert route[:n]==[d[0]for d in path] and n<len(route)
            assert all(k[2]>=n for k,m in rows)
            arrival=ticket["arrival"];charged+=n
            prefix=[a-bb for a,bb in zip(arrival["paid"],pr["paid"],strict=True)]
            assert prefix==[0,0,(n-2)//2,n]
            assert arrival["root"]==[f,x]and n==arrival["step"]
            action,draw,issue=ticket["choice"];assert action==route[n]
            assert arrival["legal"]==(1 if n==8 else steps+1)and (n==8)==(draw=="forced")
            assert draw in ("weighted","forced","explore")
            rec.update(x=x,plan_step=n,draw=draw,issue=issue,choice=action,
                       incumbent=program(cut,f,"learner"),rival=program(cut,f,"rival"))
            stats["chosen"]+=int(lot=="Q");stats["prefix_steps_"+lot]+=n
            stats["at_"+draw+"_"+lot]+=1
            if action:stats["declined_"+lot]+=1;continue
            index=(t,ep,n);m=events[index];u=m["pre"];probe_keys.add(index)
            assert u["pair"]==[f,x]and u["before"]==pr["before"]and u["bank"]==pr["bank"]
            assert u["intent"]==[ticket["seal"],lot,n,target["forecast"]]
            if issue:assert tickets[index]["pre"]["issue"]["seal"]==issue
            value=m["returned"];recorded_branch=None
            if target["forecast"]:
                a,d=target["forecast"]
                recorded_branch=("UNANSWERED"if value is None else"FIRST"if value==a else"SECOND"if value==d else"OTHER")
                assert m["planned"]==[recorded_branch,header["branches"][recorded_branch]]
                if value is not None:
                    assert (m["row"] in inc["incumbent_objections"])==(recorded_branch!="FIRST")
            rec.update(measurement=desc(m),observation=recorded_branch,target=value,direct=physical(m),fresh=fresh(m))
            stats["applied_"+lot]+=1
            if value is None:continue
            stats["answered_"+lot]+=1;stats["direct_"+lot]+=int(physical(m))
            stats["fresh_"+lot]+=int(fresh(m))
            r=m["row"];assert at<=r<cuts[cut+4]["through"]
            after=inc["learner"]
            role=next((s for s in ("support","adverse","undefined","positive")if r in after[s]),None)if after else None
            assert not after or role
            rec.update(role=role,following=inc["status"],objection=r in inc["incumbent_objections"])
            if lot!="Q":continue
            stats["investigation"]+=1;stats["branch_"+recorded_branch]+=1
            if not physical(m):continue
            stats["discretionary"]+=int(draw=="weighted")
            stats["distinction"]+=int(recorded_branch in ("FIRST","SECOND"))
            if not rec["objection"]or inc["status"]not in ("REVISE","WITHDRAW"):continue
            stats["correction"]+=1
            if not after or role not in ("support","adverse")or cut+4>=end:continue
            stats["subsequent"]+=1;rec["after"]=program(cut+4,f,"learner");rec["later"]=[]
            for k2,m2 in events.items():
                u2=m2["pre"]
                if u2["review"]!=cut+4 or u2["pair"][0]!=f or u2["pair"][1]==x:continue
                stats["next_contact"]+=1
                if not fresh(m2)or not m2["hits"][0]or u2["prior_d"]==m2["returned"]:continue
                rec["later"].append(dict(position=list(k2),measurement=desc(m2),prior=u2["prior_d"],
                                           target=m2["returned"]))
                stats["development"]+=1
        assert left==page["intent_remaining"]and charged==page["cost"].get("plan_steps",0)
        if t%4==0:stats["unused"]+=len(left)
    assert probe_keys=={k for k,e in events.items()if "intent"in e["pre"]}
    assert stats["matched"]==stats["expired"]+stats["unused"]+sum(stats["n_"+k]for k in p["intent_lots"])
    stats["distinct_matched"]=len(pairs);stats["distinct_focal"]=len(focal)
    stats["qualified"]=int(all(stats["n_"+k]>=2 for k in p["intent_lots"]))
    stats["advantage"]=int(stats["qualified"] and stats["correction"]>0 and all(
        stats["episode_correction_Q"]*stats["n_"+k]>stats["episode_correction_"+k]*stats["n_Q"]for k in ("P","B")))
    return dict(counts=dict(stats),episodes=reports,inventory=ledger)


def audit_forward(doc,p,pages,cache,cuts,events,tickets,assigned,by_ep,row_at,demand,program,physical,fresh,desc,choice,first,past):
    """Link acquisition, current commitment, actual payment and downstream use.
    No program evaluation, actor repetition, candidate generation or refit.
    """
    seed=doc["seed"];end=p["periods"];b=p["boundary"]
    header=doc["state"]["inquiry"]["header"];steps=len(doc["state"]["actions"])
    assert header["forward_lots"]==p["forward_lots"]==["T","P","B"]
    assert header["first_forward_cut"]==p["first_forward_cut"]==b
    assert header["forward_limit"]==p["forward_limit"]==1<<23
    history=past["pages"]+pages
    baseline=past["header"]["frontier"]
    assert baseline["period"]==header["reference"]==p["reference"]==b-len(past["pages"])
    source={baseline["period"]:baseline}
    source.update({z["period"]:z["review"] for z in history if "review"in z})
    assert sorted(source)==list(range(b-len(past["pages"]),end+1,4))
    direct={}
    for page in history:
        for z in page["decisions"]:
            if physical(z):
                row=z["row"];pre=z["pre"]
                assert cache[row]==[*pre["pair"],z["answer"]]and row not in direct
                assert z["seal"]==digest(pre)
                direct[row]=(page["period"],z)
    for pos,m in events.items():
        u=m["pre"];v=u["assembly"]
        if v is not None:
            state,d,novel,binary=v
            assert (state=="available")==bool(d)and (d is None or len(d)==64)
            assert novel==bool(d and first.get(d,u["bank"])>=u["bank"])
            assert u["d"][0]==(d if novel and binary and u["pair"][0]>=2 and u["pair"][0]!=u["pair"][1]else None)
    def tag(a):return digest([a["code"],a["guard"]])if a else None
    def authenticate(f,origin,cut):
        birth=origin["birth"];h=str(f)
        assert baseline["period"]<birth<=cut
        case=source[birth]["procedures"][h];a=case["learner"]
        prior=source[birth-4]["procedures"].get(h,{}).get("learner")
        assert origin["f"]==f and case["status"]==origin["kind"] in ("REVISE","PROPOSE")
        assert tag(a)==origin["acquired"]!=origin["previous"]==tag(prior)
        assert (prior is None)==(case["status"]=="PROPOSE")
        for t in range(birth+4,cut+1,4):
            q=source[t]["procedures"][h]
            assert q["status"]=="MAINTAIN"and tag(q["learner"])==tag(a)
        new=[]
        for r in a["support"]:
            if r not in direct:continue
            t,m=direct[r]
            if not birth-4<t<=birth:continue
            assert source[birth-4]["through"]<=r<source[birth]["through"]
            assert m["pre"]["pair"][0]==f and r in source[cut]["procedures"][h]["learner"]["support"]
            pr=m["pre"];kind="direct"
            if pr.get("intent")and pr["intent"][1]=="Q":
                kind="Q";assert m["planned"][0]in ("FIRST","SECOND","OTHER")
            elif pr.get("prospect")and pr["prospect"][1]=="T":kind="T"
            challenge=r in case["incumbent_objections"]
            if challenge and kind=="Q":assert m["planned"][0]in ("SECOND","OTHER")
            new.append([r,kind,challenge,r in a["pair"]])
        assert new==origin["roles"] and new
    stats=Counter({name:0 for name in ["issued","paired","realized","discretionary","increment","repair","inquiry","specific","extension","advantage"]})
    reports=[];ledger=[];probe_keys=set();pairs=set();focal=set()
    def decision(tag,*fields):
        data=":".join([tag,str(seed),*map(str,fields)])
        return int.from_bytes(sha256(data.encode("ascii")).digest()[:8],"big")
    def recorded(route,root,size,cutrow):
        assert len(route)==size and size in (1,3,5,7)
        stack=[]
        for a,v,r in route:
            if a:assert 1<=a<=steps and choice(a)==v and r is None
            else:
                x=stack.pop();f=stack.pop()
                assert 0<=r<cutrow and cache[r]==[f,x,v] and v is not None
            stack.append(v)
        assert stack==[root]
    for page in pages:
        t=page["period"];cut=page["cut"]
        if t==cut+1:
            block=page["forward_book"];v=block["pre"];ops=v["options"];at=v["through"]
            assert digest(v)==block["seal"] and cut==v["cut"] and at==page["rows_before"]==cuts[cut]["through"]
            assert v["bank"]==page["bank_before"] and v["limit"]==p["forward_limit"]
            counts=Counter(v["counts"]);types=Counter()
            assert len(v["stream"])==64 and len(ops)==counts["forward_options"]
            assert counts["forward_examined"]+counts["forward_unwitnessed"]+counts["forward_unvisited"]==counts["forward_heads"]*v["bank"]
            assert counts["forward_examined"]<=v["limit"]
            assert counts["forward_unvisited"]>=0 and counts["forward_acquired"]>=counts["forward_heads"]>=len(v["families"])
            spans={};sources={};singles=0
            for family in v["families"]:
                f=family["f"];g=family["counts"];note=family["origin"];width=family["width"]
                assert width in (0,1,3,5,7)and f not in sources and f>=2
                authenticate(f,note,cut)
                program(cut,f,"learner")
                assert family["binary"]==cuts[cut]["procedures"][str(f)]["learner"]["assembled"]
                sources[f]=dict(note,binary=family["binary"]);spans[f]=width
                assert sum(g.values())<=v["bank"]and (width!=0 or g.get("unwitnessed")==v["bank"])
                types.update(g)
                singles+=len(family["unpaired"])
                if g.get("unseen"):stats["issuing_head_cuts"]+=1
            assert sum(types.values())==counts["forward_examined"]+counts["forward_unwitnessed"]
            assert all(counts["forward_"+k]==num for k,num in types.items())
            assert all(page["cost"].get(k,0)==num for k,num in counts.items())
            assert sum(o["targets"]for o in ops)+singles==types["unseen"]
            stats.update({"supply_"+k:z for k,z in types.items()})
            stats["issued"]+=types["unseen"];stats["paired"]+=len(ops)
            stats["singleton"]+=singles;stats["unvisited"]+=counts["forward_unvisited"]
            stats["acquired_head_cuts"]+=counts["forward_acquired"]
            stats["eligible_head_cuts"]+=counts["forward_heads"]
            stats["forward_calls"]+=counts["forward_calls"]
            costed=set()
            for op in ops:
                f=op["f"];w=op["width"];key=(f,w)
                assert key not in costed and spans[f]+w+1<=p["horizon"]
                recorded(op["route"],f,spans[f],at);costed.add(key)
                assert 1<=op["targets"]<=op["pool"] and 2<=op["pool"]
                assert op["rank"]==decision("new_target",cut,f,w)%op["targets"]
                i=op["T"]["rank"];j=decision("new_peer",cut,f,w)%(op["pool"]-1)
                assert 0<=i<op["pool"] and op["P"]["rank"]==j+int(j>=i)
                assert op["T"]["candidate"]is True and op["T"]["x"]!=op["P"]["x"]
                for side in ("T","P"):
                    a=op[side];x=a["x"];k=a["forecast"]
                    assert 0<=x<v["bank"]and f!=x and row_at.get((f,x),len(cache))>=at
                    recorded(a["route"],x,w,at)
                    assert len(k)==64 and a["candidate"]==(first.get(k,v["bank"])>=v["bank"])
                    assert set(a["compare"])=={"before","single","early","rival"}
                    assert (a["compare"]["before"][0]=="absent")== (sources[f]["previous"] is None)
                    for state,y in a["compare"].values():
                        assert state in ("absent","available","outside","missing","bound")
                        assert (state=="available")==bool(y) and (y is None or len(y)==64)
                stats["peer_unseen"]+=int(op["P"]["candidate"])
                target=(f,op["T"]["x"]);pairs.add(target);focal.add(f)
            ledger.append(dict(cut=cut,seal=block["seal"],survey=v["stream"],
                               counts=dict(counts),origins=list(sources.values()),options=ops))
            left=list(range(len(ops)))
        else:assert "forward_book"not in page
        lo=page["rows_before"];hi=doc["periods"][str(t)][1]
        occupied={x["pre"]["episode"]for x in page["intents"]}
        stale=defaultdict(list);admitted={};charged=0
        for ep,i,now,roots in page["forward_expired"]:
            assert roots and lo<=now<=hi and 1<=ep<=len(page["turns"])
            o=ops[i]
            assert roots==[s for s in ("T","P")if row_at.get((o["f"],o[s]["x"]),len(cache))<now]
            stale[ep].append(i);stats["expired"]+=1
        for ticket in page["prospects"]:
            pr=ticket["pre"];ep=pr["episode"]
            assert 1<=ep<=len(page["turns"]) and ep not in admitted
            assert digest(pr)==ticket["seal"] and pr["cut"]==cut and pr["book"]==block["seal"]
            assert lo<=pr["before"]<=hi and (t,ep)not in assigned and ep not in occupied
            admitted[ep]=ticket
        for ep in sorted(set(stale)|set(admitted)):
            assert (t,ep)not in assigned and ep not in occupied
            for i in stale[ep]:left.remove(i)
            if ep not in admitted:continue
            ticket=admitted[ep];pr=ticket["pre"]
            lot=pr["lot"];i=pr["number"];o=ops[i];f=o["f"]
            assert pr["offered"]==len(left) and pr["rank"]==decision("new_admit",t,ep)%(steps+len(left))
            assert left.pop(pr["rank"])==i and lot==p["forward_lots"][decision("new_assignment",t,ep)%3]
            assert 1<=pr["ordinary"]<=steps
            assert all(row_at.get((f,o[s]["x"]),len(cache))>=pr["before"]for s in ("T","P"))
            route=page["turns"][ep-1];rows=by_ep[t,ep]
            delta=[x-y for x,y in zip(ticket["end_paid"],pr["paid"],strict=True)]
            assert len(delta)==4 and min(delta)>=0 and delta[-1]==len(route)
            changed=choice(route[0])!=choice(pr["ordinary"])
            successes=[desc(m)for _,m in rows if fresh(m)and m["pre"]["pair"][0]==f and m["pre"]["assembly"] and m["pre"]["assembly"][1]==m["returned"]]
            stats["n_"+lot]+=1;stats["moved_"+lot]+=int(changed)
            stats["episode_product_"+lot]+=int(bool(successes))
            stats["episode_fresh_"+lot]+=int(any(fresh(m)for _,m in rows))
            stats["episode_direct_"+lot]+=int(any(physical(m)for _,m in rows))
            stats["episode_steps_"+lot]+=len(route)
            stats["episode_allocs_"+lot]+=sum(delta[:2])
            rec=dict(t=t,ep=ep,cut=cut,lot=lot,number=i,seal=ticket["seal"],f=f,
                     ordinary=pr["ordinary"],route=route,changed=changed,paid=delta,
                     successes=successes,origin=sources[f],inside=[desc(m)for _,m in rows])
            reports.append(rec)
            if lot=="B":
                assert route[0]==pr["ordinary"]and "arrival"not in ticket
                continue
            target=o[lot];x=target["x"];path=o["route"]+target["route"];n=len(path)
            assert route[:n]==[d[0]for d in path] and n<len(route)
            assert all(k[2]>=n for k,m in rows)
            arrival=ticket["arrival"];charged+=n
            prefix=[a-bb for a,bb in zip(arrival["paid"],pr["paid"],strict=True)]
            assert prefix==[0,0,(n-2)//2,n]
            assert arrival["root"]==[f,x]and n==arrival["step"]
            action,draw,issue=ticket["choice"];assert action==route[n]
            assert arrival["legal"]==(1 if n==8 else steps+1)and (n==8)==(draw=="forced")
            assert draw in ("weighted","forced","explore")
            rec.update(x=x,plan_step=n,draw=draw,issue=issue,choice=action,
                       incumbent=program(cut,f,"learner"),candidate=target["candidate"],compare=target["compare"])
            stats["chosen"]+=int(lot=="T");stats["prefix_steps_"+lot]+=n
            stats["at_"+draw+"_"+lot]+=1
            if action:stats["declined_"+lot]+=1;continue
            index=(t,ep,n);m=events[index];u=m["pre"];probe_keys.add(index)
            assert u["pair"]==[f,x]and u["before"]==pr["before"]and u["bank"]==pr["bank"]
            assert u["prospect"]==[ticket["seal"],lot,n,target["forecast"]]
            if issue:assert tickets[index]["pre"]["issue"]["seal"]==issue
            issued=target["forecast"];actual=m["returned"]
            still_absent=first.get(issued,v["bank"]+u["bank"])>=u["bank"]
            assert u["assembly"]==["available",issued,still_absent,rec["origin"]["binary"]]
            success=fresh(m)and issued==actual
            if success:assert still_absent and successes and m["hits"][0]==rec["origin"]["binary"]
            rec.update(measurement=desc(m),predicted=issued,actual=actual,
                       available=still_absent,direct=physical(m),fresh=fresh(m),hit=actual==issued,
                       constructed=success)
            stats["applied_"+lot]+=1
            stats["direct_"+lot]+=int(physical(m))
            stats["fresh_"+lot]+=int(fresh(m));stats["constructed_"+lot]+=int(success)
            stats["late_known_"+lot]+=int(target["candidate"]and not still_absent)
            if actual is None:continue
            stats["answered_"+lot]+=1;stats["hit_"+lot]+=int(actual==issued)
            if lot!="T" or not success:continue
            stats["realized"]+=1
            stats["binary_realized"]+=int(rec["origin"]["binary"])
            stats["discretionary"]+=int(draw=="weighted")
            before=rec["compare"]["before"]
            if before[1]==actual:continue
            stats["increment"]+=1;stats["before_"+before[0]]+=1
            roles=rec["origin"]["roles"]
            repair=any(z[2]for z in roles)
            inquiry=any(z[2]and z[1]=="Q"for z in roles)
            specific=all(rec["compare"][i][1]!=actual for i in ("single","early","rival"))
            stats["repair"]+=int(repair);stats["inquiry"]+=int(inquiry);stats["specific"]+=int(specific)
            used=[];y=m["answer"]
            for key,child in events.items():
                if key[:2]<=(t,ep)or y not in child["pre"]["pair"]or not physical(child):continue
                assert child["row"]>m["row"]
                used.append(dict(at=list(key),receipt=desc(child),fresh=fresh(child),hit=child["hits"][0]))
            extension=any(v["fresh"]for v in used)
            stats["used"]+=int(bool(used));stats["extension"]+=int(extension)
            rec.update(increment=True,repair=repair,inquiry=inquiry,specific=specific,uses=used,extension=extension)
        assert left==page["forward_remaining"]and charged==page["cost"].get("forward_steps",0)
        if t%4==0:stats["unused"]+=len(left)
    assert probe_keys=={k for k,e in events.items()if "prospect"in e["pre"]}
    assert stats["paired"]==stats["expired"]+stats["unused"]+sum(stats["n_"+k] for k in p["forward_lots"])
    stats["distinct_matched"]=len(pairs);stats["distinct_focal"]=len(focal)
    stats["qualified"]=int(all(stats["n_"+k]>=2 for k in p["forward_lots"]))
    stats["advantage"]=int(stats["qualified"] and stats["realized"]>0 and all(
        stats["episode_product_T"]*stats["n_"+k]>stats["episode_product_"+k]*stats["n_T"]for k in ("P","B")))
    return dict(counts=dict(stats),episodes=reports,inventory=ledger)

def check_echo(p,pages,cuts,events):
    """Validate observed signed controls and paid work, never project them."""
    labels=p["echo"]
    assert labels==["before","early","single","rival"]
    counters={q["period"]:Counter()for q in pages}
    table=Counter()
    for (period,ep,step),m in events.items():
        pre=m["pre"];a=pre["assembly"]
        required=bool(a and a[0]=="available" and a[2] is True)
        assert required==("echo"in pre)
        if not required:continue
        assert digest(pre)==m["seal"] and pre["review"]==(period-1)//4*4
        cut=pre["review"];f=str(pre["pair"][0]);cost=counters[period]
        assert set(pre["echo"])==set(labels)
        table["eligible"]+=1
        for name in labels:
            view=cuts[cut-4 if name=="before"else cut]["procedures"].get(f,{})
            item=view.get("learner"if name=="before"else name)
            state,word,sig=pre["echo"][name]
            assert sig==(digest([item["code"],item.get("guard")])if item else None)
            assert state in ("absent","outside","available","missing","bound")
            assert (state=="absent")== (item is None)
            if state=="outside":assert item.get("guard")
            if state=="available":
                assert isinstance(word,str)and len(word)==64 and all(c in "0123456789abcdef"for c in word)
            else:assert word is None
            if state not in ("absent","outside"):
                cost["echo_"+name+"_calls"]+=1
                cost["echo_"+name+"_weight"]+=item["n"]
            table[name+"_"+state]+=1
    for q in pages:
        expect=counters[q["period"]]
        assert {k:v for k,v in q["cost"].items()if k.startswith("echo_")}==dict(expect)
        table.update(expect)
    return dict(table)

def survey(doc,p,past):
    cp=doc["state"];pages=cp["inquiry"]["pages"];cache=cp["app_cache"]
    prior=past["pages"][-1]["review"]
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
    def choice(x):
        assert type(x)is int and 0<=x<=steps
        return actions[x-1]if x else -1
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
            for i,u in enumerate(route):assert type(u)is int and -1<=u<=steps
        for entry in q["offers"]:
            v=entry["pre"];ep=v["ep"];j=v["step"];key=(t,ep,j);route=q["turns"][ep-1]
            assert digest(v)==entry["seal"]and v["cut"]==cut and key not in tickets
            tickets[key]=entry
            s=sum(1 if a else -1 for a in route[:j])
            legal=[0 if s>=2 else 1,steps*int(s+1<=p["horizon"]-j)+int(s>=2)]
            assert v["legal"]==legal and s>=1
            a=route[j];views=v["views"]
            assert len(views)==4 and (views[slot]==a or "issue"in v or "endorsement"in v) and all(legal[0]<=i<sum(legal)for i in views)
            assert a>=0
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
                    assert sh["views"][1]==views[slot] and ("endorsement" in v or a==views[slot])
                elif cut==b+4:
                    assert sh["scores"][0]==sh["scores"][1]and sh["views"][0]==sh["views"][1]
                    assert sh["projections"][0]==sh["projections"][1]
                if a:assert sh["projections"][0][0]==sh["projections"][2][0]
                stats["nonempty_comparison"]+=1
                for i,tag in enumerate(("previous","initial","local")):
                    diff=choice(views[slot])!=choice(sh["views"][i])
                    stats["moved_vs_"+tag]+=int(diff)
                    if d==sh["scores"][i]:assert views[slot]==sh["views"][i]
                if a and d==sh["scores"][2]:assert views[slot]==sh["focal"]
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
    prior_cuts={z["period"]:z["review"]for z in past["pages"] if "review"in z}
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

    header=cp["inquiry"]["header"]
    assert header["first_rival_cut"]==p["first_rival_cut"]==b+4
    assert header["local_assignments"]==p["local_assignments"]==["Q","P","B"]
    assert header["branches"]==dict(FIRST="contest_rival",SECOND="contest_incumbent",
                                     OTHER="contest_both",UNANSWERED="unresolved")
    stats.update({k:demand[k]for k in ("question_menus","question_unmeasured","question_distinct",
                "screen_single","screen_disjoint","screen_missing","screen_bound","screen_agree",
                "screen_dispute","rival_calls","rival_weight")})
    assert sum(v for k,v in stats.items()if k.startswith("screen_"))==stats["question_unmeasured"]
    for tag in ("question","steering","investigation","distinction","correction","development","use","advantage"):
        stats[tag]=0
    competitors=[];memo={}
    def program(cut,f,kind):
        k=(cut,f,kind)
        if k in memo:return memo[k]
        item=cuts[cut]["procedures"][str(f)][kind]
        assert item and len(item["pair"])==2 and len(item["support"])>=2
        assert set(item["pair"]+item["support"])<=set(item["positive"])
        for group in (item["pair"],item["support"]):
            assert all(0<=r<cuts[cut]["through"] and cache[r][0]==f for r in group)
            assert len({cache[r][2] for r in group})>=2 and None not in {cache[r][2] for r in group}
        memo[k]=dict(pair=item["pair"],n=item["n"],guard=item["guard"],program=digest(item["code"]),
                     support=len(item["support"]),inside=set(item["pair"])<=set(item["support"]))
        return memo[k]
    for cut in p["blocks"]:
        rec=cuts[cut];contested=0;both_unrestricted=0;objections=0
        for s,case in rec["procedures"].items():
            f=int(s);objections+=len(case["incumbent_objections"])
            if case["incumbent_objections"]:assert case["status"] in ("REVISE","WITHDRAW")
            if not case["rival"]:continue
            contested+=1
            a=program(cut,f,"learner");d=program(cut,f,"rival")
            assert a["program"]!=d["program"]and a["support"]>=d["support"]
            both_unrestricted+=int(not a["guard"]and not d["guard"])
        assert contested==rec["effort"].get("contested",0)
        assert objections==rec["effort"].get("incumbent_objections",0)
        competitors.append(dict(cut=cut,rivals=contested,both_unrestricted=both_unrestricted,
                                incumbent_objections=objections,subsequent=cut<end))
        if cut<end:
            stats["available_heads"]+=contested
            stats["both_unrestricted"]+=both_unrestricted
    row_at={(f,x):j for j,(f,x,_)in enumerate(cache)}
    assert len(row_at)==len(cache)
    cases=[];probe_keys=set();episodes=set();offered=set();heads=set();answered=set()
    def salt(word,z):
        k=f"{word}:{doc['seed']}:{z['period']}:{z['episode']}:{z['step']}"
        return int.from_bytes(sha256(k.encode("ascii")).digest()[:8],"big")
    for key,entry in tickets.items():
        t,ep,j=key;v=entry["pre"];q=v.get("issue")
        if not q:continue
        assert key[:2]not in episodes;episodes.add(key[:2])
        rec=q["pre"];stamp=q["seal"];cut=v["cut"]
        assert stamp==digest(rec) and rec["branches"]==header["branches"]
        assert [rec["period"],rec["episode"],rec["step"],rec["cut"]]==[t,ep,j,cut]
        assert b<cut<t<=cut+4 and j>0 and "on"not in v and v["sampled"]=="weighted"
        assert rec["rows"]==v["before"]>=cuts[cut]["through"] and rec["bank"]==v["bank"]
        possible=rec["push"]
        assert possible==sorted(set(possible))and sum(1<<a for a in possible)==v["possible"]
        assert q["rotation"]==salt("issue_rotation",rec)%max(1,len(possible))
        lot=q["lot"];assert lot==p["local_assignments"][salt("issue_assignment",rec)%3]
        q_choice,p_choice,ordinary=q["views"]
        low,width=v["legal"]
        assert all(low<=a<low+width for a in q["views"])
        assert bool(q_choice)==bool(p_choice)and v["views"][0]==ordinary
        route=pages[t-b-1]["turns"][ep-1]
        action=route[j]
        assert action==q["views"][p["local_assignments"].index(lot)]
        options=rec["options"];indices=[row[0]for row in options]
        assert indices==sorted(set(indices)) and indices
        assert all(low<=a<low+width and (not a or a in possible)for a in indices)
        for op,f,x,first_key,second_key in options:
            assert 2<=f<v["bank"]and 0<=x<v["bank"]and f!=x and row_at.get((f,x),len(cache))>=v["before"]
            if op:assert x==choice(op)
            assert first_key!=second_key and len(first_key)==len(second_key)==64
            program(cut,f,"learner");program(cut,f,"rival")
            offered.add((f,x));heads.add(f)
        stats["question"]+=1;stats["offered"]+=len(indices);stats["n_"+lot]+=1
        stats["with_apply"]+=int(0 in indices)
        stats["recall_episode"]+=int(key[:2]in assigned)
        selected=q["selected"]
        assert selected==(indices.index(action)if action in indices else None)
        bucket={choice(a) for a in indices}
        selected_any=choice(action)in bucket
        assert selected_any==(selected is not None)
        steered=lot=="Q"and selected_any and choice(ordinary)not in bucket
        stats["steering"]+=int(steered)
        stats["moved_"+lot]+=int(choice(ordinary)!=choice(action))
        stats["q_local"]+=int(choice(q_choice)in bucket and choice(ordinary)not in bucket)
        stats["q_vs_p"]+=int(choice(q_choice)in bucket and choice(p_choice)not in bucket)
        stats["p_vs_q"]+=int(choice(q_choice)not in bucket and choice(p_choice)in bucket)
        stats["q_label_rotation_changes"]+=int(q_choice!=p_choice)
        marked=dict(t=t,ep=ep,step=j,cut=cut,lot=lot,seal=stamp,action=action,views=q["views"],options=options,
                    steering=steered,prefix=assigned.get(key[:2]),selected=selected,draw=v["draw"],
                    before=v["before"],bank=v["bank"])
        cases.append(marked)
        if selected is None:continue
        a,f,x,first_key,second_key=options[selected]
        assert a==action and [f,x]==[v["f"],v["x"]]
        stats["selected_"+lot]+=1
        marked.update(incumbent=program(cut,f,"learner"),rival=program(cut,f,"rival"))
        k=j+int(a>0)
        if k>=len(route)or route[k]:
            assert a
            stats["lost_push_"+lot]+=1;continue
        link=(t,ep,k);m=events[link];z=m["pre"]
        assert link not in probe_keys;probe_keys.add(link)
        assert z["issue"]==[stamp,selected,first_key,second_key]and z["pair"]==[f,x]
        assert z["before"]==v["before"]and z["bank"]==v["bank"]
        target=m["returned"]
        branch=("UNANSWERED"if target is None else "FIRST"if first_key==target else
                "SECOND"if second_key==target else "OTHER")
        assert m["observation"]==[branch,header["branches"][branch]]
        marked.update(measurement=desc(m),observation=m["observation"],target=target,step_measured=k)
        stats["applied_"+lot]+=1;stats["branch_"+branch]+=1
        if target is None:continue
        r=m["row"];inc=cuts[cut+4]["procedures"][str(f)];next_prog=inc["learner"]
        assert cuts[cut]["through"]<=r<cuts[cut+4]["through"]
        assert (r in inc["incumbent_objections"])==(branch!="FIRST")
        if next_prog:
            role=next((s for s in ("support","adverse","undefined","positive")if r in next_prog[s]),None)
            assert role
        else:role=None
        diff=branch in ("FIRST","SECOND")
        charged=physical(m)
        corrected=bool(charged and branch!="FIRST"and inc["status"]in ("REVISE","WITHDRAW"))
        marked.update(role=role,next_status=inc["status"],physical=charged,fresh=fresh(m),discriminated=diff,
                      corrected=corrected)
        answered.add((f,x))
        stats["answered_"+lot]+=1;stats["direct_"+lot]+=int(charged)
        stats["direct_fresh_"+lot]+=int(fresh(m))
        stats["direct_diff_"+lot]+=int(charged and diff)
        stats["direct_change_"+lot]+=int(corrected)
        if not steered:continue
        stats["investigation"]+=1;stats["distinction"]+=int(diff)
        if not corrected:continue
        stats["correction"]+=1
        if not next_prog or role not in ("support","adverse") or cut+4>=end:continue
        marked["revised"]=program(cut+4,f,"learner")
        stats["subsequent_window"]+=1
        later=[]
        for slot2,m2 in events.items():
            u=m2["pre"];s,y=u["pair"]
            if not (s==f and y!=x and u["review"]==cut+4):continue
            stats["next_contact"]+=1
            if not fresh(m2)or not m2["hits"][0]or u["prior_d"]==m2["returned"]:continue
            t2,e2,j2=slot2;v2=tickets[slot2]["pre"]
            sh=v2.get("shadow");ordinary_weighted=bool(sh and "issue"not in v2 and "endorsement"not in v2)
            used=ordinary_weighted and sh["views"][0]!=0
            if sh:assert sh["projections"][0][0]==u["prior_d"]
            assert not used or (v2["sampled"]=="weighted" and v2["views"][0]==0 and v2["scores"][0][0]&1)
            later.append(dict(position=list(slot2),measurement=desc(m2),prior=u["prior_d"],
                              target=m2["returned"],use=used))
            stats["development"]+=1;stats["use"]+=int(used)
        marked["later"]=later
    assert probe_keys=={k for k,e in events.items()if "issue"in e["pre"]}
    assert stats["question"]==demand["questions"]==demand["menu_dispute"]
    assert stats["offered"]==demand["screen_dispute"]
    stats.update(distinct_pairs=len(offered),distinct_heads=len(heads),distinct_answers=len(answered))
    qualified=all(stats["n_"+k]>=2 for k in ("Q","P","B"))
    stats["qualified"]=int(qualified)
    stats["advantage"]=int(qualified and stats["distinction"]>0 and
        all(stats["direct_diff_Q"]*stats["n_"+k]>stats["direct_diff_"+k]*stats["n_Q"]for k in("P","B")))
    planned=audit_plans(doc,p,pages,cache,cuts,events,tickets,assigned,by_ep,row_at,demand,
                        program,physical,fresh,desc,choice)
    prospective=audit_forward(doc,p,pages,cache,cuts,events,tickets,assigned,by_ep,row_at,demand,
                              program,physical,fresh,desc,choice,first,past)
    register=audit_carry(doc,p,pages,cache,cuts,events,by_ep,row_at,demand,physical,fresh,desc,choice,first)
    echo=check_echo(p,pages,cuts,events)
    texture=audit_texture(register,shapes,cuts)
    revision=audit_revision(register,cuts,events,fresh,desc,end)
    assert set(texture["counts"])=={"transform","double","fork","contrast","extension"}
    assert set(revision["counts"])=={"revision","later","increment","correction"}
    counts={**texture["counts"],**revision["counts"]}
    assert all(type(v)is int and v>=0 for v in counts.values())
    assert counts["revision"]>=counts["later"]>=counts["increment"]>=counts["correction"]
    assert register["counts"]["chain"]>=counts["transform"]
    assert all(counts[k]<=counts["transform"] for k in ("double","fork","contrast","extension"))
    radii=trace(texture,register,shapes,cuts)
    ancestry=part_inventory(radii,shapes)
    material=part_count(texture,radii,ancestry,end)
    counts=material["counts"]
    assert set(counts)==set(["vector","transported","assembled","interior","unique","third","rebuilt","carried"]) and all(type(v)is int and v>=0 for v in counts.values())
    def common(m):
        return bool(m and physical(m) and m["answer"]==m["pre"]["bank"] and
                    m["answer"]not in inside and len(set(m["pre"]["pair"]))==2)
    def contains(tree,part):
        return _occurrences(part,tree)>0
    bottom=bottom_audit(register,events,cache,actions,shapes,fresh,common,contains,p["horizon"])
    slots=summarize(bottom,register,events,cache,shapes,fresh,contains,p["minimum_slots"])
    counts=slots["counts"]
    assert set(counts)==set(["contact","first","production","change","weighted","joined","forecast","extension","gain"]) and all(type(v)is int and v>=0 for v in counts.values())
    observer=sustained(past,pages,events,cache,b)
    durable=progress_score(observer,events,shapes,fresh,contains,b)
    counts=durable["counts"]
    assert list(counts)==list(TESTS) and all(type(x)is int and x>=0 for x in counts.values())
    assert cp["inquiry"]["header"]["domain_comparisons"]==p["domain_comparisons"]
    additional=sum(len(canon(z["domain"]))-1 for z in pages if "domain" in z)
    additional+=sum(len(canon(m["pre"]["domain"]))-1 for m in events.values() if "domain" in m["pre"])
    assert additional<=p["domain_volume_limit"]==cp["inquiry"]["header"]["domain_volume_limit"]==4000000
    observation=domain_audit(doc["seed"],b,pages,events,cache,cuts,shapes)
    scoped=domain_score(observation,events,shapes,fresh,contains,b,pages,cache)
    counts=scoped["counts"]
    assert list(counts)==list(DOMAIN_TESTS) and all(type(v)is int and v>=0 for v in counts.values())
    cases130=audit_endorsement(doc["seed"],b,pages,events,cache,shapes,tickets,actions,names)
    assert len(cases130)==sum(len(q["endorsements"])for q in pages)
    earned=earned_score(cases130,events,shapes,fresh,contains,b,p["horizon"],p["standardized_min"])
    counts=earned["counts"]
    assert list(counts)==list(EARNED_TESTS) and all(type(v)is int and v>=0 for v in counts.values())
    traced=audit_twice(doc["seed"],b,pages,events,cuts,shapes,names)
    assert len(traced)==sum("twice" in v["pre"] for v in events.values())
    twice_bytes=sum(len(canon(m["pre"]["twice"]))-1 for m in events.values() if "twice" in m["pre"])
    assert twice_bytes<=p["twice_volume_limit"]
    chained=score_twice(traced,events,pages,shapes,fresh,contains,b)
    counts=chained["counts"]
    assert list(counts)==list(TWICE_TESTS) and all(type(v)is int and v>=0 for v in counts.values())
    return dict(counts=counts,twice=chained,twice_bytes=twice_bytes,earned=earned,scoped=scoped,panel=observation,domain_bytes=additional,durable=durable,sustained=observer,bottom=bottom,callable_slot=slots,material=material,fragments=radii,preimages=ancestry,
                texture=texture,revision=revision,echo=echo,carry=register,prospects=prospective,
                planning=planned,legacy=dict(stats),questions=cases,inventory=competitors,
                episode_count=sum(len(z["turns"])for z in pages),cost=dict(demand),books=books)

def analyse(c,home,seed):
    start=time.process_time();wall=time.monotonic()
    p=plan_for(c);check(home)
    assert home.resolve()==HOME
    _,_,origin=input_info(p,seed)
    parent,h,authority=source(p,seed)
    assert authority==origin["state_digest"]
    from .source import archive_entry
    from .joint_volume import rejoin
    past=parent["inquiry"];old_joint=parent["joint_review"]
    del parent
    gc.collect()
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
        expanded=gzip.decompress(body);del body
        assert len(expanded)<=p["maximum_body"]
        doc=json.loads(expanded);del expanded
        restored=rejoin(archive_entry(seed),old_joint,doc["state"])
        del old_joint
        gc.collect()
        cuts[m],costs[m]=inspect(doc,m,p,seed,origin,past)
        reads[m]=survey(doc,p,past)
        timing[m]=doc["periods"]
        del doc
        gc.collect()
    metrics={m:reads[m]["counts"] for m in ARMS}
    counts=dict(metrics["D"])
    totals={m:sum(costs[m][k]for k in ("exec_allocs","theory_allocs"))for m in ARMS}
    assert all(v>0 for v in totals.values())
    out=dict(joint_volume=restored,cohort=c,seed=seed,history105=p["history105"][str(seed)],status="ORIGINAL_LOG_CHECKED",
             reproduced=False,arms=list(ARMS),binding=by_arm,terminal=cuts,source=origin,steps=timing,
             histories=reads,history110=p["history110"],source_transport=p["source_transport"][str(seed)],
             history111=p["history111"],input_report111=p["reports111"][str(seed)],source_110=p["source_110"][str(seed)],
             history112=p["history112"],history113=p["history113"],history114=p["history114"],history115=p["history115"],history116=p["history116"],history117=p["history117"],history118=p["history118"],history119=p["history119"],history120=p["history120"],history121=p["history121"],history122=p["history122"],history130=p["history130"],history129=p["history129"],history128=p["history128"],history127=p["history127"],history126=p["history126"],history125=p["history125"],history124=p["history124"],history123=p["history123"],input_report123=p["reports123"][str(seed)],counts=counts,resource=costs,
             log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    dest=home/(c+"-reports")/(str(seed)+".json")
    put_atomic(dest,canon(out))
    print("LOGGED",seed,out["status"],counts,out["log_cost"],flush=True)

if __name__=="__main__":analyse(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
