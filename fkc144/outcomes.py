"""Consecutive review bridges in the measured record. Never call the policy."""
from collections import Counter, defaultdict
from .cache_words import certify
from .use_log import kept
from .reentry_log import audit

TESTS=["assigned","different","target","episode","x_hit","linked","third","opportunity","bridge","joined","stale_error","after"]
WINDOWS=(20,24,28)

def inventory(samples,events,cuts,pages,cache):
    paths={}; full={}; accepted={}; menu={}
    for b in WINDOWS:
        menu[b]=pages[b]["actions"]
        assert all(q["actions"]==menu[b] for q in pages[b:b+4])
        before=pages[b]["rows_before"]
        full[b],=certify(menu[b],cache,[before])
        accepted[b]={}; paths[b]={}
        for note in samples:
            a=tuple(note["at"])
            if not b-4<a[0]<=b: continue
            m=events[a];u=m["pre"];f,x=u["pair"];y=m["answer"]
            if not(m["status"]=="ANSWER" and m["kind"]=="DIRECT" and y==u["bank"]
                   and note["readings"]["L"]==["available",m["returned"],True]):continue
            case=cuts[b]["procedures"].get(str(f)) or {}
            item=case.get("learner")
            if case.get("status")!="MAINTAIN"or not item or m["row"]not in item["support"]:continue
            assert y not in accepted[b]and m["row"]<before and cache[m["row"]]==[f,x,y]
            accepted[b][y]=a
            recipe=full[b].get(y)
            if recipe and len(recipe[0]) in (3,5,7):
                assert y not in menu[b]
                paths[b][y]=recipe
    assert sum(map(len,accepted.values()))==len(set().union(*accepted.values()))
    return paths,accepted,full

GROUPS=("all","equal","different","earned")
LABELS="LSEUXOG"

def compare(records):
    result={}
    fields="n changed head_changed recovered planned strict hits x_hits credits any_strict any_forecast no_copy measured_target censored".split()
    for k in GROUPS:
        g={lot:{f:0 for f in fields} for lot in "RB"}
        for rec in records:
            if k not in rec["groups"]:continue
            for f in fields:
                g[rec["lot"]][f]+=int(rec["flags"][f])
        r,b=g["R"],g["B"]
        g["assessed"]=min(r["n"],b["n"])>=3
        g["cross"]=r["strict"]*b["n"]-b["strict"]*r["n"]
        g["episode_cross"]=r["any_strict"]*b["n"]-b["any_strict"]*r["n"]
        g["positive"]=int(g["assessed"] and g["cross"]>0)
        g["episode_positive"]=int(g["assessed"] and g["episode_cross"]>0)
        g["x_cross"]=r["x_hits"]*b["n"]-b["x_hits"]*r["n"]
        g["x_positive"]=int(g["assessed"] and g["x_cross"]>0)
        result[k]=g
    return result

def strata(records):
    strata=defaultdict(Counter);rivals=defaultdict(Counter);joint=Counter()
    for r in records:
        test=r["stale"]
        state=r["direction"]+"_"+test[1]+("_novel" if test[1]=="available" and test[4] else "_not_novel")
        diff="equal" if "equal" in r["groups"] else "different"
        key=f'{diff}:{r["length"]}:{state}:{r["lot"]}'
        strata[key].update({k:int(v)for k,v in r["flags"].items()})
        if r["flags"]["strict"]:
            for group in r["groups"]:
                for k,(status,answer)in r["ratings"].items():
                    rivals[group+":"+r["lot"]+":"+k].update(["n",status,answer])
            if r["flags"]["joined"]:
                joint["O:"+r["ratings"]["O"][1]+" G:"+r["ratings"]["G"][1]]+=1
    return dict(strata),dict(rivals),dict(joint)

def revised(samples,events,cuts,cache):
    """Independent reconstruction; only rows in the preceding four pages."""
    decisions={b:set() for b in WINDOWS}
    proof={}
    for b in WINDOWS:
        steps=Counter(); rows=[]
        current=cuts[b]["procedures"]; previous=cuts[b-4]["procedures"]
        for a in samples:
            at=tuple(a["at"])
            if not b-4<at[0]<=b: continue
            u=events[at]; z=u["pre"]; f,x=z["pair"]
            if u["status"]!="ANSWER" or u.get("kind")!="DIRECT" or f==x: continue
            steps["direct"]+=1
            old=(previous.get(str(f)) or {}).get("learner")
            case=current.get(str(f)) or {}
            body=case.get("learner")
            state,digest,_=a["readings"]["L"]
            if state!="available":continue
            steps["available"]+=1
            if u["returned"]==digest:continue
            steps["wrong"]+=1
            r=u["row"]; assert old and cache[r]==[f,x,u["answer"]]
            if case.get("status")!="REVISE" or not body:continue
            steps["revised"]+=1
            if body["code"]!=old["code"] or old["n"]!=body["n"]:continue
            steps["same_price_code"]+=1
            if body.get("guard")==old.get("guard") or r not in case["incumbent_objections"]:continue
            steps["witnesses"]+=1
            decisions[b].add(f)
            rows.append([f,r,list(at),digest,u["returned"]])
        proof[str(b)]=dict(funnel=dict(steps),witnesses=rows,heads=sorted(decisions[b]))
    return decisions,proof

def observe(seed,samples,events,trace,cuts,pages,cache,shapes,names,fresh,contains,later):
    paths,accepted,full=inventory(samples,events,cuts,pages,cache)
    challenged,proof=revised(samples,events,cuts,cache)
    probes=audit(seed,pages,later,cache,cuts,names,events,trace,paths,challenged)
    index={tuple(x["at"]):x for x in samples}
    episodes=defaultdict(list)
    for a,m in events.items():
        if a[0]>=21:episodes[a[:2]].append(a)
    def hit(a):
        m=events[a];return bool(fresh(m)and index[a]["readings"]["L"]==["available",m["returned"],True])
    def credit(a):
        return hit(a) and kept(index[a],events[a],cuts)
    debit=defaultdict(list)
    for page in pages:
        for e in page["debits"]:
            d=e["data"];debit[page["period"],d["ep"]].append(d)
    records=[];links={};rosters=[];windows={}
    for b in WINDOWS:
        ws=Counter()
        ws.update(accepted=len(accepted[b]),inventory=len(paths[b]),first_steps=sum(b<t<=b+4 for t,*_ in later))
        for y,(w,rows)in sorted(paths[b].items()):
            rosters.append(dict(cut=b,y=y,origin=accepted[b][y],recipe=w,rows=rows))
        prev={k:v for k,v in links.items() if v["review"]==b}
        for y,v in prev.items():
            assert y in accepted[b]and accepted[b][y]==tuple(v["at"])
            recipe=full[b].get(y);width=len(recipe[0])if recipe else 0
            v.update(width=width,accessible=y in paths[b])
            assert (width in (3,5,7))==v["accessible"]
            ws["previous"]+=1;ws["width_"+str(width)]+=1
        for d in probes:
            t,ep=d["period"],d["ep"]
            if not b<t<=b+4:continue
            y=d["y"];a=t,ep;ws["panels"]+=1
            src=prev.get(y)
            touched=any(i[0] in challenged[b]for i in d["tests"])
            ws["changed_test"]+=int(touched)
            for test in d["tests"]:
                if src is not None:
                    assert src["accessible"]
                    src["tested"]+=1;ws["tested_occurrences"]+=1
                    if src["first_test"]is None:src["first_test"]=[t,ep,test[0],test[1],test[2],test[4]]
            if d["lot"] is None:
                assert d["R"] is None or d["B"] is None
                ws["no_nominee"]+=1
                ws["C_only" if d["B"] is not None else "L_only" if d["R"] is not None else "neither"]+=1
                continue
            h=d["target"];lot=d["lot"];word=d["word"];n=len(word)
            assert y in paths[b] and list(paths[b][y][0])==word
            src=prev.get(y)
            if src is not None:assert src["tested"]and src["accessible"]
            actual=pages[t-1]["turns"][ep-1]
            ws["assigned"]+=1;ws[lot]+=1
            visible=sorted(episodes[a])
            strict=[e for e in visible if fresh(events[e])]
            actual_hits=[e for e in strict if hit(e)]
            contacts=[e for e in visible if y in events[e]["pre"]["pair"]]
            exact=[e for e in visible if events[e]["pre"]["pair"]==[h,y]]
            at=(t,ep,n+1)
            recovered=False;operand=False;birth=False;matches=False;supported=False
            z=row=None;root=None;plain=False;switched=False
            # Only already earned, immediately preceding credits define eligibility.
            same=d["R"]==d["B"]
            assert lot in ("R","B")and h==d[lot]and pages[t-1]["actions"][actual[0]-1]==h
            group=["all","equal"if same else"different"]
            baseline=next(i for i in d["tests"] if i[0]==d["B"])
            proposal=next(i for i in d["tests"] if i[0]==h)
            guarded=next(i for i in d["tests"] if i[0]==d["R"])
            assert baseline[4] and baseline[2]=="available" and guarded[4] and guarded[1]=="available"
            assert proposal[4] and proposal[1 if lot=="R" else 2]=="available"
            direction="equal"
            if not same:
                first=next(i for i in d["tests"] if i[0] in (d["R"],d["B"]))
                assert touched and first[0] in challenged[b]
                direction="veto" if first[0]==d["B"] else "expansion"
                assert first[1 if direction=="veto" else 2]=="outside"
                ws[direction]+=1
            if not same and src is not None:group.append("earned")
            xhit=False


            u=trace.get((t,ep,n));m=events.get(at)
            recovered=bool(u and u["mode"]=="cached" and u["answer"]==y)
            operand=bool(recovered and m and m["pre"]["pair"]==[h,y])
            assert (len(actual)>n)==recovered and (len(actual)>n+1)==operand
            assert len(debit[a])==min(len(actual),n+2) and debit[a][0]["ordinary"]==d["ordinary"]
            if operand:
                assert exact==[at]
                row=m["row"];z=m["answer"];birth=bool(fresh(m));matches=hit(at);supported=credit(at)
                plain=birth and not contains(shapes[z],shapes[y])
                assert index[at]["readings"]["X"]==["available",proposal[3],True]
                xhit=bool(birth and proposal[3]==m["returned"])
                assert matches==(xhit and proposal[1]=="available")
                if supported:
                    assert z not in links and h!=y and z!=y and row is not None
                    chain=(src["chain"] if src else [])+[z]
                    assert len(chain)==len(set(chain))
                    root=chain[0]
                    links[z]=dict(lot=lot,y=z,head=h,target=y,at=at,row=row,review=b+4,chain=chain,
                        width=None,accessible=None,tested=0,first_test=None,
                        nominations=[],operands=[],children=[],switches=[],other_contacts=[])
                    if src is not None:
                        assert src["row"]<row and b==src["review"]
                        src["children"].append(z)
                        switched=(h!=src["head"])
                        if switched:src["switches"].append(z)
            if src is not None:
                src["nominations"].append([t,ep,lot])
                if operand:src["operands"].append(at)
            changed=any(e["chosen"]!=e["ordinary"]for e in debit[a])
            ratings={}
            if birth:
                for k in LABELS:
                    state,dig,_=index[at]["readings"][k]
                    verdict=("abstain" if state!="available" else
                             "correct" if dig==m["returned"] else "wrong")
                    ratings[k]=[state,verdict]
            joined=supported and "earned" in group and lot=="R"
            stale_error=bool(direction=="veto" and lot=="B" and operand and m["status"]=="ANSWER"
                             and m.get("kind")=="DIRECT" and m["returned"]!=proposal[3])
            flags=dict(n=True,changed=changed,head_changed=actual[0]!=d["ordinary"],recovered=recovered,planned=operand,strict=birth,hits=matches,x_hits=xhit,
                       credits=supported,no_copy=plain,switched=switched,any_strict=bool(strict),
                       any_forecast=bool(actual_hits),measured_target=bool(exact),censored=len(actual)<n+2,
                       joined=joined,stale_error=stale_error)
            records.append(dict(cut=b,at=a,head=h,target=y,origin=accepted[b][y],length=n,
                                lot=lot,proposal=proposal,
                                stale=baseline,direction=direction,changed_test=touched,challenged_head=h in challenged[b],R=d["R"],B=d["B"],groups=group,
                                ordinary=pages[t-1]["actions"][d["ordinary"]-1],

                                actual=actual,row=row,answer=z,prior=src["at"]if src else None,
                                root=root,flags=flags,births=strict,forecast_hits=actual_hits,
                                ratings=ratings,measured=exact,contacts=contacts))
        for a,m in events.items():
            if not b<a[0]<=b+4:continue
            for u in set(m["pre"]["pair"]):
                if u in prev and a not in prev[u]["operands"]:
                    prev[u]["other_contacts"].append([*a,m["row"],bool(fresh(m))])
        windows[str(b)]=dict(ws)
    origins=[v for v in links.values() if v["review"]<32]
    assert all(v["accessible"] is not None for v in origins)
    groups=compare(records)
    third={x["chain"][0]for x in links.values() if len(x["chain"])==3}
    earned=groups["earned"];diff=groups["different"]
    for r in records:
        r["flags"]["after"]=bool(r["flags"]["joined"] and r["cut"]==24 and links[r["answer"]]["children"])
    counts=dict(assigned=len(records),
        different=sum(diff[k]["n"] for k in "RB"),target=diff["positive"],
        episode=diff["episode_positive"],linked=sum(bool(v["children"]) for v in origins),
        third=len(third),x_hit=diff["x_positive"],
        after=sum(bool(r["flags"]["after"]) for r in records),
        opportunity=int(earned["assessed"]),bridge=earned["positive"],
        joined=sum(r["flags"]["joined"]for r in records),
        stale_error=sum(r["flags"]["stale_error"]for r in records))
    assert set(counts)==set(TESTS)
    assert counts["assigned"]>=counts["different"]>=counts["joined"]>=counts["after"] and counts["stale_error"]<=diff["B"]["n"]
    assert len(origins)>=counts["linked"]>=counts["third"] and counts["opportunity"]>=counts["bridge"]
    assert counts["joined"]==earned["R"]["credits"]
    for k in ("R","B"):
        assert groups["all"][k]["n"]==groups["equal"][k]["n"]+diff[k]["n"]
        assert earned[k]["n"]<=diff[k]["n"]
        assert diff[k]["hits"]<=diff[k]["x_hits"]<=diff[k]["strict"]
    detail,rivals,joint=strata(records)
    assert sum(r["flags"]["credits"]for r in records)==len(links)
    assert len({tuple(e["at"])for e in records})==len(records)
    assert all(v["chain"][-1]==v["y"]and len(v["chain"])<=3 for v in links.values())
    return dict(counts=counts,proof=proof,roster=rosters,strata=detail,rivals=rivals,joint=joint,census=windows,groups=groups,records=records,
                credits=list(links.values()),third_roots=sorted(third),right_censored=len(links)-len(origins))
