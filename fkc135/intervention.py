"""Census and ballot on signed original measurements, no procedural replay."""
from collections import Counter,defaultdict
from .use_log import kept,classification,LABELS

TESTS=("available","disagreement","routed","changed","forecast","effective","use","linked",
       "construction","anticipation","advantage","joint")
RATES=("construction","anticipation","advantage","joint")
LOTS="WB"
SUMS=("n","changed","first_changed","second_changed","second","recovered","realized","missing_step",
      "measured","answered","direct","strict","issued","explicit_wrong","strict_hit","x_hit","support",
      "returned","operand","contact","answered_later","strict_later","productive","predictive","maintained","linked")
AUX=("guarded","outside","other_issued","stock_overlap","alternative_disagrees","tail_use","effective")

def rates(groups):
    """Denominator includes every pre-assigned disagreement, not just actual hits."""
    a,b=groups["different"]["W"],groups["different"]["B"]
    left,right=a["n"],b["n"]
    def compare(metric):
        u,v=a[metric],b[metric]
        assert 0<=u<=left and 0<=v<=right
        return dict(population="different",event=metric,a="W",b="B",n=[left,right],yes=[u,v],
                    enough=min(left,right)>=3,cross=u*right-v*left)
    tests={k:[compare(m)]for k,m in zip(RATES,("strict","strict_hit","productive"))}
    tests["joint"]=tests["construction"]+tests["advantage"]
    return {k:dict(trials=v,assessed=min(left,right)>=3,extra=(k!="joint" or a["linked"]>0),
               won=(min(left,right)>=3 and all(t["cross"]>0 for t in v) and (k!="joint" or a["linked"]>0)))
            for k,v in tests.items()}

def score(slates,samples,events,trace,cuts,shapes,fresh,contains):
    idx={tuple(r["at"]):r for r in samples}
    assert len(idx)==len(samples)
    assert set(idx)=={a for a,m in events.items() if a[0]>=17 and
                       m["pre"]["pair"][0]>=2 and m["pre"]["pair"][0]!=m["pre"]["pair"][1]}
    by_id=defaultdict(list);returns=defaultdict(list)
    for at,row in trace.items():
        if at[0]<=16:continue
        if row["answer"] is not None:returns[row["answer"]].append(at)
        for y in set(row["pair"]):by_id[y].append(at)
    def hit(a):
        return bool(a in idx and fresh(events[a]) and idx[a]["readings"]["L"][2]
                    and idx[a]["readings"]["L"][1]==events[a]["returned"])
    def loc(a):
        return dict(at=list(a),**trace[a])
    records=[];links=defaultdict(set);births=set()
    observed=Counter({k:0 for k in ("probed","tests","no_W","W_guarded","blind_eligible","guarded_probes","tested_y_values","distinct_contexts")})
    contexts=set();targets=set()
    groups={arm:{lot:Counter({k:0 for k in SUMS+AUX}) for lot in LOTS} for arm in ("all","different","same")}
    first_rows={lot:defaultdict(set) for lot in LOTS}
    for d,second in slates:
        t,ep,step=d["period"],d["ep"],d["step"];key=t,ep,8
        assert step==5 and 17<=t<=24
        lot=d["lot"];w=d["W"];b0=d["B"]
        observed["probed"]+=1;observed["tests"]+=len(d["tests"])
        observed["guarded_probes"]+=int(d["guarded"])
        tests={r[0]:r for r in d["tests"]};targets.update(tests)
        assert len(tests)==len(d["tests"])==min(d["total"],16)
        contexts.add((d["cut"],d["f"],tuple(tests)))
        if w is None:
            assert lot is None and d["chosen"]==d["ordinary"] and second is None
            observed["no_W"]+=1;continue
        assert lot in LOTS and tests[w][3]=="available" and tests[w][6]
        different=w!=b0
        observed["W_guarded"]+=int(d["guarded"])
        observed["blind_eligible"]+=int(tests[b0][3]=="available" and tests[b0][6])
        y0=d[lot]
        chosen=tests[y0]
        bh=tests[b0]
        assert d["chosen"]==chosen[1] and d["next"]==chosen[2]
        first_change=d["ordinary"]!=d["chosen"]
        second_change=second is not None and second["ordinary"]!=second["chosen"]
        changed=first_change or second_change
        flag={k:False for k in SUMS+AUX}
        flag.update(n=True,changed=changed,first_changed=first_change,second_changed=second_change,
                    second=second is not None,guarded=d["guarded"],outside=chosen[3]=="outside",
                    other_issued=bh[4]=="available" and bh[6],stock_overlap=not changed and second is not None,
                    alternative_disagrees=bh[4]=="available" and tests[w][5]!=bh[5])
        route=trace.get((t,ep,7))
        p=trace.get(key);m=events.get(key)
        if route is not None:
            assert second is not None and route["mode"]=="cached" and route["answer"]==y0
            flag["recovered"]=True
        if p is not None:
            assert route is not None and p["pair"]==[d["f"],y0] and p["mode"]=="measured" and m is not None
            flag["realized"]=True
        assert (m is not None)==flag["realized"]
        flag.update(missing_step=p is None,measured=m is not None)
        entry=dict(at=[t,ep,step],cut=d["cut"],model=d["model"],lot=lot,different=different,
                   f=d["f"],W=w,B=b0,ordinary=[d["ordinary"],second["ordinary"] if second else None],
                   chosen=[d["chosen"],d["next"]],tested=chosen,blind=bh,winner=tests[w],
                   route=loc((t,ep,7)) if route is not None else None,
                   physical=loc(key) if p is not None else None,flags=flag,
                   status=m["status"] if m else None,kind=m["kind"] if m else None)
        records.append(entry)
        flag["issued"]=bool(chosen[3]=="available" and chosen[6])
        if m is not None:
            flag["answered"]=m["status"]=="ANSWER"
            flag["direct"]=flag["answered"] and m["kind"]=="DIRECT"
            flag["strict"]=fresh(m)
            assert key in idx
            entry["controls"]=classification(idx[key],m)
            if flag["issued"]:
                flag["explicit_wrong"]=flag["direct"] and chosen[5]!=m["returned"]
                flag["strict_hit"]=flag["strict"] and chosen[5]==m["returned"]
            flag["x_hit"]=flag["strict"] and chosen[6] and chosen[5]==m["returned"]
            assert flag["strict_hit"]==hit(key)
        if flag["strict"]:
            assert flag["direct"] and key in idx and m["answer"] not in births
            y=m["answer"];births.add(y)
            assert d["cut"]==idx[key]["cut"]
            cut=d["cut"]+4
            source_hit=hit(key)
            flag["support"]=source_hit and kept(idx[key],m,cuts)
            entry.update(birth=idx[key],origin_hit=source_hit,review=cut,remaining=32-cut)
            first={};freq=Counter()
            def memo(role,b):
                freq[role]+=1
                if role not in first:
                    first[role]=loc(b)
                    if trace[b]["row"] is not None:first_rows[lot][role].add(trace[b]["row"])
            for b in returns[y]:
                if b[0]>cut:
                    memo("returned",b);memo("returned_"+trace[b]["mode"],b)
            for b in by_id[y]:
                if b[0]<=cut:continue
                v=trace[b]
                memo("operand",b)
                side="both" if v["pair"]==[y,y] else "left" if v["pair"][0]==y else "right"
                memo("operand_"+side,b)
                if v["mode"]=="cached":
                    memo("cached_operand",b);continue
                memo("contact",b)
                z=events[b]
                if z["status"]!="ANSWER":continue
                memo("answered_later",b)
                if not fresh(z):continue
                assert b in idx and z["answer"]!=y
                memo("strict_later",b)
                if contains(shapes[z["answer"]],shapes[y]):
                    memo("literal",b);continue
                memo("productive",b);memo("productive_"+side,b)
                if b[0]>=25:memo("tail_use",b);flag["tail_use"]=True
                links[z["row"]].add(m["row"])
                if not hit(b):continue
                memo("predictive",b)
                if not kept(idx[b],z,cuts):continue
                memo("maintained",b)
                if lot=="W" and changed and flag["support"]:memo("linked",b)
            for label in SUMS[SUMS.index("returned"):]:flag[label]=label in first
            assert all(flag[k]>=flag[l] for k,l in zip(SUMS[SUMS.index("returned"):-1],SUMS[SUMS.index("operand"):]))
            if flag["linked"]:
                z=tuple(first["linked"]["at"])
                entry["linked_witness"]=idx[z]
                entry["linked_controls"]=classification(idx[z],events[z])
            entry.update(earliest=first,occurrences=dict(freq))
        flag["effective"]=bool(flag["support"] and changed and flag["strict_hit"])
        assert all(type(v) is bool for v in flag.values())
        assert flag["realized"]<=flag["recovered"]<=flag["second"]
        for arm in ("all","different" if different else "same"):groups[arm][lot].update(flag)
    observed.update(tested_y_values=len(targets),distinct_contexts=len(contexts))
    assert all(groups["all"][x]==groups["different"][x]+groups["same"][x]for x in LOTS)
    assert len(records)==sum(z["n"]for z in groups["all"].values())
    assert len(records)+observed["no_W"]==len(slates)
    assert all(len(v)<=2 for v in links.values())
    comparison=rates(groups);w=groups["all"]["W"]
    counts=dict(available=len(records),disagreement=sum(z["n"]for z in groups["different"].values()),
                routed=w["realized"],changed=sum(r["lot"]=="W" and r["flags"]["realized"] and r["flags"]["changed"]for r in records),
                forecast=w["strict_hit"],effective=w["effective"],use=w["productive"],linked=w["linked"],
                **{k:int(v["won"])for k,v in comparison.items()})
    assert counts["linked"]<=counts["effective"]<=counts["forecast"]<=counts["routed"]<=counts["available"]
    assert counts["linked"]<=counts["use"]<=counts["routed"]
    assert set(counts)==set(TESTS)
    return dict(counts=counts,groups=groups,rates=comparison,census=dict(observed),records=records,
                first_rows={k:{z:sorted(rows)for z,rows in v.items()}for k,v in first_rows.items()},
                productive_rows={str(k):sorted(v)for k,v in links.items()})
