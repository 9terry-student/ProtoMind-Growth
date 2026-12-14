"""Original signed choice accounting only: no learner or policy invocation."""
from collections import Counter,defaultdict
from .use_log import kept,classification,LABELS

TESTS=("available","matched","changed","forecast","effective","refuted","specificity",
       "construction","use","linked","advantage","joint")
RATES=("specificity","construction","advantage","joint")
LOTS="WRN"
SUMS=("n","changed","missing_step","cached","measured","answered","direct","strict",
      "issued","explicit_wrong","strict_hit","support","returned","operand","contact",
      "answered_later","strict_later","productive","predictive","maintained","linked")

def rates(groups):
    """No rates rounded or gated on availability of an answer."""
    out={}
    def contrast(arm,label,a,b):
        left,right=groups[arm][a],groups[arm][b]
        m,n=left["n"],right["n"];u,v=left[label],right[label]
        assert 0<=u<=m and 0<=v<=n
        return dict(population=arm,event=label,a=a,b=b,n=[m,n],yes=[u,v],
                    enough=min(m,n)>=3,cross=u*n-v*m)
    out["specificity"]=[contrast("matched","strict_hit","W","R")]
    out["construction"]=[contrast("all","strict","W","N")]
    out["advantage"]=[contrast("all","productive","W","N")]
    out["joint"]=[contrast("matched","strict","W",k) for k in "RN"]+out["specificity"]
    return {k:dict(trials=v,assessed=all(x["enough"]for x in v),
               won=all(x["enough"] and x["cross"]>0 for x in v))for k,v in out.items()}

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
    records=[];links=defaultdict(set);births=set();observed=Counter()
    groups={arm:{lot:Counter({k:0 for k in SUMS}) for lot in LOTS} for arm in ("all","matched","single")}
    first_rows={lot:defaultdict(set) for lot in LOTS}
    for d in slates:
        t,ep,step=d["period"],d["ep"],d["step"];key=t,ep,step+1
        assert step==7 and 17<=t<=24
        lot=d["lot"];w=d["W"];r=d["R"];changed=d["ordinary"]!=d["chosen"]
        observed["probed"]+=1;observed["tests"]+=len(d["tests"])
        observed["rival_available"]+=int(r is not None)
        if w is None:
            assert lot is None and not changed
            observed["no_W"]+=1;continue
        assert lot in LOTS
        matched=r is not None
        observed["W_ordinary"]+=int(w==d["ordinary"]);observed["R_ordinary"]+=int(r==d["ordinary"])
        tests={z[0]:z for z in d["tests"]}
        assert tests[w][1]=="available" and tests[w][4]
        if matched:
            assert tests[r][1]=="outside" and tests[r][4]
            observed["same_forecast"]+=int(tests[w][3]==tests[r][3])
        chosen=tests.get(d["chosen"]);flag={k:False for k in SUMS}
        flag.update(n=True,changed=changed)
        if lot=="N" or lot=="R"and not matched:assert not changed
        # Structural opportunity never conditions the assigned denominator.
        p=trace.get(key);m=events.get(key)
        flag.update(missing_step=p is None,cached=bool(p and p["mode"]=="cached"),measured=m is not None)
        entry=dict(at=[t,ep,step],cut=d["cut"],model=d["model"],lot=lot,matched=matched,
                   f=d["f"],W=w,R=r,ordinary=d["ordinary"],chosen=d["chosen"],tested=chosen,
                   physical=loc(key) if p is not None else None,flags=flag,
                   status=m["status"] if m else None,kind=m["kind"] if m else None)
        records.append(entry)
        flag["issued"]=bool(chosen and chosen[4])
        if m is not None:
            flag["answered"]=m["status"]=="ANSWER"
            flag["direct"]=flag["answered"] and m["kind"]=="DIRECT"
            flag["strict"]=fresh(m)
            if key in idx:entry["controls"]=classification(idx[key],m)
            if flag["issued"]:
                assert key in idx
                flag["explicit_wrong"]=flag["direct"] and chosen[3]!=m["returned"]
                flag["strict_hit"]=flag["strict"] and chosen[3]==m["returned"]
            if lot=="W":assert flag["strict_hit"]==hit(key)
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
        assert all(type(v) is bool for v in flag.values())
        assert sum(int(flag[v]) for v in ("missing_step","cached","measured"))==1
        for arm in ("all","matched" if matched else "single"):groups[arm][lot].update(flag)
    assert all(groups["all"][x]==groups["matched"][x]+groups["single"][x] for x in LOTS)
    assert len(records)==sum(z["n"] for z in groups["all"].values())
    assert len(records)+observed["no_W"]==len(slates)
    assert all(len(v)<=2 for v in links.values())
    comparison=rates(groups);w=groups["all"]["W"];r=groups["matched"]["R"]
    counts=dict(available=len(records),matched=sum(z["n"] for z in groups["matched"].values()),
                changed=w["changed"],forecast=w["strict_hit"],
                effective=sum(x["lot"]=="W" and x["flags"]["changed"] and x["flags"]["support"] for x in records),
                refuted=r["explicit_wrong"],use=w["productive"],linked=w["linked"],
                **{k:int(v["won"]) for k,v in comparison.items()})
    assert counts["linked"]<=counts["effective"]<=counts["forecast"]<=counts["available"]
    assert counts["linked"]<=counts["use"]<=counts["available"]
    assert set(counts)==set(TESTS)
    return dict(counts=counts,groups=groups,rates=comparison,census=dict(observed),records=records,
                first_rows={k:{z:sorted(rows)for z,rows in v.items()}for k,v in first_rows.items()},
                productive_rows={str(k):sorted(v) for k,v in links.items()})
