"""Original-ledger incidences only, no program, policy, or proof invocation."""
from collections import Counter,defaultdict
from .domain_log import _evidence,_version,_baselines

TESTS=("exposure","issued","first","support","contact","productive","linked","silent","contrary","beyond","advanced","contested")
LABELS=tuple("LSEUXOG")
OPPONENTS=tuple("SEUXOG")

def trace_models(cuts,cache):
    """Verify starting rows, ordered fit support and recorded status. No refit."""
    by_head=defaultdict(list);lo=0;older={};inventory={}
    for cut in range(4,33,4):
        review=cuts[cut];hi=review["through"];book=review["procedures"]
        assert 0<=lo<=hi<=len(cache)
        for r in range(lo,hi):
            f,x,y=cache[r]
            if y is not None:by_head[f].append(r)
        assert set(book)=={str(f) for f in by_head}
        assert review["observations"]==sum(map(len,by_head.values()))==hi-review["unanswered"]
        states=Counter()
        for f,rows in by_head.items():
            case=book[str(f)];scope=set(rows)
            assert case["training"]==len(rows)
            _baselines(case,rows,scope,cache)
            for slot in ("learner","rival"):
                _evidence(case[slot],scope,cache)
                if case[slot] is not None:_version(case[slot])
            before=_version(older.get(str(f),{}).get("learner"));after=_version(case["learner"])
            status=(("UNRESOLVED" if after is None else "PROPOSE") if before is None else
                    "WITHDRAW" if after is None else "MAINTAIN" if before==after else "REVISE")
            assert case["status"]==status
            states[status]+=1
            assert set(case["incumbent_objections"])<=scope
            if before is None:assert not case["incumbent_objections"]
        assert all(review["effort"].get(k,0)==v for k,v in states.items())
        inventory[str(cut)]=dict(through=hi,heads=len(book),successful=review["observations"],states=dict(states))
        older=book;lo=hi
    assert lo==len(cache)
    return inventory

def classification(r,m):
    vals={}
    for k in LABELS:
        status,word,new=r["readings"][k]
        if status!="available":vals[k]="silent"
        elif m["status"]!="ANSWER":vals[k]="unjudged"
        else:vals[k]="correct" if word==m["returned"] else "wrong"
    return vals

def kept(r,m,cuts):
    """Positive *support*, not just compatibility or positive training set."""
    if r["learner"] is None:return False
    next_cut=r["cut"]+4
    case=cuts[next_cut]["procedures"][str(r["pair"][0])]
    item=case["learner"]
    return bool(case["status"]=="MAINTAIN" and item is not None and
                _version(item)==r["learner"] and m["row"] in item["support"])

def score(samples,events,trace,cuts,shapes,fresh,contains):
    """One ballot per history. Sources distinct, not independent witnesses."""
    idx={tuple(r["at"]):r for r in samples}
    assert len(idx)==len(samples)
    assert set(idx)=={a for a,m in events.items() if a[0]>=17 and m["pre"]["pair"][0]>=2
                       and m["pre"]["pair"][0]!=m["pre"]["pair"][1]}
    # "Strict" includes selected direct, observed, nonprimitive and non-self.
    by_side=defaultdict(list);returns=defaultdict(list)
    for at,v in trace.items():
        if at[0]<=16:continue
        if v["answer"]is not None:returns[v["answer"]].append(at)
        for y in set(v["pair"]):by_side[y].append(at)
    def hit(a):
        return bool(a in idx and fresh(events[a]) and idx[a]["readings"]["L"][2] and
                    idx[a]["readings"]["L"][1]==events[a]["returned"])
    def point(a):
        v=trace[a]
        return dict(at=list(a),**v)
    # Origin denominator includes unknown heads, abstentions and rowless stops.
    counts=Counter({k:0 for k in TESTS});census=Counter()
    table={window:{label:Counter() for label in LABELS} for window in ("origin","later")}
    controls={stage:{key:Counter() for key in OPPONENTS} for stage in ("first","productive","linked")}
    witnesses=[];index=[]
    role_rows=defaultdict(set)
    by_event=defaultdict(set);successes=set()
    for r in samples:
        a=tuple(r["at"]);m=events[a]
        is_origin=a[0]<=24;window="origin" if is_origin else "later"
        answers=classification(r,m)
        direct=m["kind"]=="DIRECT" and m["status"]=="ANSWER"
        strict=fresh(m)
        assert not strict or direct
        for label in LABELS:
            t=table[window][label];state,word,new=r["readings"][label]
            t["total"]+=1;t["status_"+state]+=1
            t["actual_"+answers[label]]+=1
            if direct:t["direct_"+answers[label]]+=1
            if strict:t["strict_"+answers[label]]+=1
            if new:t["forecast_new"]+=1
            if new and strict and answers[label]=="correct":t["strict_hit_new"]+=1
        census[window+"_eligible"]+=1;census[window+"_direct"]+=int(direct)
        census[window+"_strict"]+=int(strict);census[window+"_hit"]+=int(hit(a))
        census[window+"_Z"]+=int("domain" in m["pre"])
        if not is_origin:continue
        first=hit(a);issued=r["readings"]["L"][2]
        assert not first or issued and r["learner"] is not None
        flags={k:False for k in TESTS}
        flags.update(exposure=r["learner"] is not None,issued=issued,first=first)
        entry=dict(at=list(a),cut=r["cut"],row=m["row"],pair=r["pair"],answer=m["answer"],
                   outcome=m["status"],kind=m["kind"],strict=strict,held_out="domain" in m["pre"],
                   measured=answers,flags=flags)
        index.append(entry)
        if first:
            assert answers["X"]==answers["L"]=="correct"
            y=m["answer"];cut=r["cut"]+4;f=r["pair"][0]
            assert y not in successes
            successes.add(y)
            flags["support"]=kept(r,m,cuts)
            w=dict(source=entry,signature=r["learner"],seal=r["seal"],versions=r["versions"],
                   readings=r["readings"],next_review=cut,
                   next_state=cuts[cut]["procedures"][str(f)]["status"],earliest={})
            witnesses.append(w)
            earliest=w["earliest"];n=Counter()
            def note(kind,b):
                n[kind]+=1
                if kind not in earliest:earliest[kind]=point(b)
            for b in returns[y]:
                if b[0]<=cut:continue
                note("returned",b);note("returned_"+trace[b]["mode"],b)
            for b in by_side[y]:
                if b[0]<=cut:continue
                p=trace[b]
                role="both" if p["pair"]==[y,y] else "left" if p["pair"][0]==y else "right"
                note("operand",b);note("operand_"+role,b)
                if p["mode"]=="cached":
                    note("cached",b);continue
                other=events[b]
                flags["contact"]=True;note("contact",b);note("contact_"+role,b)
                if other["status"]!="ANSWER":
                    note("unanswered",b);continue
                if not fresh(other):
                    note("non_strict",b);continue
                assert b in idx and other["answer"]!=y
                if contains(shapes[other["answer"]],shapes[y]):
                    note("literal",b);continue
                note("productive",b);note("productive_"+role,b)
                by_event[other["row"]].add(m["row"])
                flags["productive"]=True
                if not hit(b):continue
                flags["linked"]=True;note("linked",b)
                if flags["support"] and kept(idx[b],other,cuts):
                    flags["advanced"]=True;note("advanced",b)
            # For each category keep the actual first position, whether or
            # not it is shared. An advanced success may follow an earlier link.
            assert bool("operand" in earliest)<=bool("returned" in earliest)
            assert not flags["productive"] or flags["contact"]
            if flags["productive"]:
                flags.update(silent=answers["G"]=="silent",contrary=answers["G"]=="wrong",
                    beyond=all(answers[k]!="correct" for k in "ES"),
                    contested=all(answers[k]=="wrong" for k in "GES"))
            for name,b in earliest.items():
                census["sources_"+name]+=1
                if b["row"] is not None:role_rows[name].add(b["row"])
            for stage in controls:
                if flags[stage]:
                    for label in OPPONENTS:controls[stage][label][answers[label]]+=1
            w["occurrences"]=dict(n)
            if "linked" in earliest:
                z=idx[tuple(earliest["linked"]["at"])]
                w["linked_forecast"]=z
            if "advanced" in earliest:
                z=idx[tuple(earliest["advanced"]["at"])]
                w["advanced_forecast"]=z
        assert all(type(v)is bool for v in flags.values())
        counts.update(flags)
    assert counts["first"]==len(witnesses)==census["origin_hit"]
    assert counts["first"]<=counts["issued"]<=counts["exposure"]<=len(index)
    assert counts["advanced"]<=counts["linked"]<=counts["productive"]<=counts["contact"]<=counts["first"]
    assert counts["advanced"]<=counts["support"]<=counts["first"]
    assert counts["silent"]+counts["contrary"]<=counts["productive"]
    assert counts["contested"]<=min(counts["contrary"],counts["beyond"])
    assert all(len(v)<=2 for v in by_event.values())
    assert all(sum(c.values())==counts[k] for k,s in controls.items() for c in s.values())
    return dict(counts=dict(counts),census=dict(census),origins=index,witnesses=witnesses,
                unique_earliest_rows={k:sorted(v) for k,v in role_rows.items()},
                productive_rows={str(k):sorted(v) for k,v in by_event.items()},
                controls=controls,comparison=table)
