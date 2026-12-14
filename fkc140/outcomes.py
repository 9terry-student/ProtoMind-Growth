"""Consecutive review bridges in the measured record. Never call the policy."""
from collections import Counter, defaultdict
from .cache_words import certify
from .use_log import kept
from .reentry_log import audit

TESTS=["inventory","assigned","earned","accessible","tested","nominated","operand","linked","switched","third","benefit","combined"]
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

def compare(records):
    result={}
    fields="n changed planned strict hits credits any_strict any_forecast no_copy measured_target".split()
    for k in ("all","earned"):
        g={lot:{f:0 for f in fields} for lot in "RN"}
        for rec in records:
            if k=="earned"and rec["prior"] is None:continue
            for f in fields:
                g[rec["lot"]][f]+=int(rec["flags"][f])
        r,n=g["R"],g["N"]
        g["assessed"]=min(r["n"],n["n"])>=3
        g["cross"]=r["any_strict"]*n["n"]-n["any_strict"]*r["n"]
        g["positive"]=int(g["assessed"] and g["cross"]>0)
        result[k]=g
    return result

def observe(seed,samples,events,trace,cuts,pages,cache,shapes,names,fresh,contains,later):
    paths,accepted,full=inventory(samples,events,cuts,pages,cache)
    probes=audit(seed,pages,later,cache,cuts,names,events,trace,paths)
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
            h=d["h"];a=t,ep;ws["panels"]+=1
            for test in d["tests"]:
                src=prev.get(test[0])
                if src is not None:
                    assert src["accessible"]
                    src["tested"]+=1;ws["tested_occurrences"]+=1
                    if src["first_test"]is None:src["first_test"]=[t,ep,h,test[1],test[3]]
            if d["lot"] is None:
                ws["no_nominee"]+=1
                continue
            y=d["target"];lot=d["lot"];word=d["word"];n=len(word)
            assert y in paths[b] and list(paths[b][y][0])==word
            src=prev.get(y)
            if src is not None:assert src["tested"]and src["accessible"]
            actual=pages[t-1]["turns"][ep-1]
            ws["assigned"]+=1;ws[lot]+=1
            visible=sorted(episodes[a])
            strict=[e for e in visible if fresh(events[e])]
            actual_hits=[e for e in strict if hit(e)]
            contacts=[e for e in visible if y in events[e]["pre"]["pair"]]
            # N may reach the exact scheduled pair by ordinary stock. Do not
            # conflate that with a debit, or count it as an R-generated child.
            exact=[e for e in visible if events[e]["pre"]["pair"]==[h,y]]
            at=(t,ep,n+1)
            recovered=False;operand=False;birth=False;matches=False;supported=False
            z=row=None;root=None;plain=False;switched=False
            if lot=="R":
                u=trace.get((t,ep,n));m=events.get(at)
                recovered=bool(u and u["mode"]=="cached" and u["answer"]==y)
                operand=bool(recovered and m and m["pre"]["pair"]==[h,y])
                assert (len(actual)>n)==recovered and (len(actual)>n+1)==operand
                assert len(debit[a])==min(len(actual)-1,n+1)
                if operand:
                    assert exact==[at]
                    row=m["row"];z=m["answer"];birth=bool(fresh(m));matches=hit(at);supported=credit(at)
                    plain=birth and not contains(shapes[z],shapes[y])
                    if matches:
                        assert next(item[2]for item in d["tests"] if item[0]==y)==m["returned"]
                    if supported:
                        assert z not in links and h!=y and z!=y and row is not None
                        chain=(src["chain"] if src else [])+[z]
                        assert len(chain)==len(set(chain))
                        root=chain[0]
                        links[z]=dict(y=z,head=h,target=y,at=at,row=row,review=b+4,chain=chain,
                            width=None,accessible=None,tested=0,first_test=None,
                            nominations=[],operands=[],children=[],switches=[],other_contacts=[])
                        if src is not None:
                            assert src["row"]<row and b==src["review"]
                            src["children"].append(z)
                            switched=(h!=src["head"])
                            if switched:src["switches"].append(z)
            else:
                assert lot=="N" and not debit[a] and actual[1]==d["ordinary"]
            if src is not None:
                src["nominations"].append([t,ep,lot])
                if operand:src["operands"].append(at)
            changed=any(e["chosen"]!=e["ordinary"]for e in debit[a])
            flags=dict(n=True,changed=changed,recovered=recovered,planned=operand,strict=birth,hits=matches,
                       credits=supported,no_copy=plain,switched=switched,any_strict=bool(strict),
                       any_forecast=bool(actual_hits),measured_target=bool(exact),censored=lot=="R"and len(actual)<n+2)
            records.append(dict(cut=b,at=a,head=h,target=y,origin=accepted[b][y],length=n,
                                lot=lot,proposal=next(i for i in d["tests"]if i[0]==y),
                                actual=actual,row=row,answer=z,prior=src["at"]if src else None,
                                root=root,flags=flags,births=strict,forecast_hits=actual_hits,
                                measured=exact,contacts=contacts))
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
    counts=dict(inventory=len(rosters),assigned=len(records),earned=len(origins),
        accessible=sum(v["accessible"] for v in origins),tested=sum(v["tested"]>0 for v in origins),
        nominated=sum(bool(v["nominations"])for v in origins),operand=sum(bool(v["operands"])for v in origins),
        linked=sum(bool(v["children"])for v in origins),switched=sum(bool(v["switches"])for v in origins),
        third=len(third),benefit=groups["earned"]["positive"])
    counts["combined"]=int(bool(counts["linked"])and counts["benefit"])
    assert set(counts)==set(TESTS)
    assert counts["earned"]>=counts["accessible"]>=counts["tested"]>=counts["nominated"]>=counts["operand"]>=counts["linked"]>=max(counts["switched"],counts["third"])
    assert sum(r["flags"]["credits"]for r in records)==len(links)
    assert len({tuple(e["at"])for e in records})==len(records)
    assert all(v["chain"][-1]==v["y"]and len(v["chain"])<=3 for v in links.values())
    return dict(counts=counts,roster=rosters,census=windows,groups=groups,records=records,
                credits=list(links.values()),third_roots=sorted(third),right_censored=len(links)-len(origins))
