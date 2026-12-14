"""Registered episode comparison. No refit, stock reconstruction or projected syntax."""
from collections import defaultdict,Counter
from .reentry_log import audit
from .cache_words import certify
from .use_log import kept

TESTS=["inventory","assigned","different","hit","held","source","contact","later","benefit","episode","nonliteral","combined"]
def rates(groups):
    r,b=groups["R"],groups["B"]
    def diff(k):
        return r[k]*b["n"]-b[k]*r["n"]
    enough=min(r["n"],b["n"])>=3
    benefit=enough and diff("strict")>0
    episode=enough and diff("any_strict")>0
    plain=enough and diff("new_no_literal")>0
    return dict(denominators=[r["n"],b["n"]],assessed=enough,
                cross=diff("strict"),episode_cross=diff("any_strict"),nonliteral_cross=diff("new_no_literal"),
                benefit=int(benefit),episode=int(episode),nonliteral=int(plain),
                combined=int(benefit and episode and plain and r["held"]>0))

def roster(samples,events,cuts,menu,cache,before):
    # The actor builds words with no table from this audit.
    table,=certify(menu,cache,[before])
    saved={};eligible={}
    for s in samples:
        a=tuple(s["at"])
        if not 17<=a[0]<=24:continue
        m=events[a];p=m["pre"];f,x=p["pair"];y=m["answer"]
        if not(m["status"]=="ANSWER" and m["kind"]=="DIRECT" and y==p["bank"]
            and s["readings"]["L"]==["available",m["returned"],True]):continue
        case=cuts[24]["procedures"].get(str(f)) or {}
        learner=case.get("learner")
        if case.get("status")!="MAINTAIN" or not learner or m["row"] not in learner["support"]:continue
        assert y not in saved and cache[m["row"]]==[f,x,y] and m["row"]<before
        saved[y]=a
        if y in table and 3<=len(table[y][0])<=7:
            assert y not in menu
            eligible[y]=table[y]
    return saved,eligible

def observe(seed,baseline,samples,events,trace,cuts,pages,cache,shapes,names,fresh,contains,later):
    menu=pages[24]["actions"]
    assert len(pages)==32 and all(q["actions"]==menu for q in pages[24:])
    opening=pages[24]["rows_before"]
    saved,paths=roster(samples,events,cuts,menu,cache,opening)
    probes=audit(seed,pages,later,cache,cuts,names,events,trace,paths)
    held={r["physical"]["answer"] for r in baseline["records"] if r["lot"]=="W" and r["flags"]["effective"]}
    assert len(held)==baseline["counts"]["effective"]
    idx={tuple(s["at"]):s for s in samples}
    byep=defaultdict(list);tail=defaultdict(list);contact=defaultdict(list)
    for a,m in events.items():
        if 25<=a[0]<=28:byep[a[:2]].append(a)
        if a[0]>=29:
            for v in set(m["pre"]["pair"]):
                contact[v].append(a)
                if fresh(m):tail[v].append(a)
    def predicted(a):
        return bool(fresh(events[a]) and idx[a]["readings"]["L"]==["available",events[a]["returned"],True])
    debits=defaultdict(list)
    for q in pages[24:28]:
        for v in q["debits"]:
            d=v["data"];debits[q["period"],d["ep"]].append(d)
    labs=("n changed recovered operand answered strict hit held source later contact any_strict any_hit any_held "
          "new_no_literal strict_events hit_events steps censored w_offer optional blind_old blind_silent "
          "blind_correct blind_wrong blind_unanswered").split()
    groups={stratum:{k:{z:0 for z in labs} for k in "RB"} for stratum in ("all","equal","different")}
    records=[];offered=set();tested=set();targets=set()
    for d in probes:
        t,ep,h=d["period"],d["ep"],d["h"]
        a=(t,ep);lot=d["lot"];y=d["target"]
        tested.update(v[0]for v in d["tests"])
        if lot is None:continue
        targets.add(y);offered.add((h,y))
        diff=d["R"]!=d["B"];blind=d["tests"][0]
        assert blind[0]==d["B"] and (not blind[-1])==diff and y==d[lot]
        assert d["width"]>=2 and len(paths[d["R"]][0])==len(paths[d["B"]][0])
        actual=pages[t-1]["turns"][ep-1];L=len(d["word"])
        at=(t,ep,L+1);prior=trace.get((t,ep,L));m=events.get(at)
        recovered=bool(prior and prior["mode"]=="cached" and prior["answer"]==y)
        operand=bool(recovered and m and m["pre"]["pair"]==[h,y])
        answered=bool(operand and m["status"]=="ANSWER")
        strict=bool(operand and fresh(m))
        hit=bool(strict and predicted(at) and next(r for r in d["tests"]if r[0]==y)[2]==m["returned"])
        support=bool(hit and kept(idx[at],m,cuts))
        subsequent=tail.get(m["answer"],[]) if hit else []
        uses=contact.get(m["answer"],[]) if hit else []
        changed=any(z["ordinary"]!=z["chosen"] for z in debits.get(a,[]))
        assert (len(actual)>L)==recovered and (len(actual)>L+1)==operand
        assert len(debits[a])==min(len(actual)-1,L+1)
        births=[b for b in byep[a]if fresh(events[b])]
        hits=[b for b in births if predicted(b)]
        supported=[b for b in hits if kept(idx[b],events[b],cuts)]
        old=diff and blind[1]=="available"
        flags=dict(n=True,changed=changed,recovered=recovered,operand=operand,answered=answered,strict=strict,
            hit=hit,held=support,source=bool(hit and y in held),later=bool(subsequent),contact=bool(uses),
            any_strict=bool(births),any_hit=bool(hits),any_held=bool(supported),w_offer=y in held,
            optional=L+1<8,new_no_literal=bool(strict and not contains(shapes[m["answer"]],shapes[y])),
            strict_events=len(births),hit_events=len(hits),steps=len(actual),censored=len(actual)<L+2,
            blind_old=old,blind_silent=diff and not old,
            blind_correct=old and lot=="B" and answered and m["returned"]==blind[2],
            blind_wrong=old and lot=="B" and answered and m["returned"]!=blind[2],
            blind_unanswered=old and lot=="B" and not answered)
        assert set(flags)==set(labs)
        for key in ("all","different" if diff else "equal"):
            for k,v in flags.items():groups[key][lot][k]+=int(v)
        records.append(dict(at=[t,ep],lot=lot,h=h,target=y,origin=list(saved[y]),length=L,
            R=d["R"],B=d["B"],different=diff,blind=blind,actual=actual,ordinary=[z["ordinary"] for z in debits.get(a,[])],flags=flags,
            planned_row=m["row"] if operand else None,planned_output=m["answer"] if answered else None,
            births=births,hits=hits,support=supported,tail=subsequent,tail_contacts=uses))
    diff=groups["different"];r=diff["R"];b=diff["B"];test=rates(diff)
    counts=dict(inventory=len(paths),assigned=len(records),different=r["n"]+b["n"])
    counts.update({k:r[k] for k in ("hit","held","source","contact","later")})
    counts.update({k:test[k] for k in ("benefit","episode","nonliteral","combined")})
    assert set(counts)==set(TESTS) and r["held"]<=r["hit"]<=r["strict"]<=r["operand"]<=r["recovered"]<=r["n"]
    assert r["later"]<=r["contact"]<=r["hit"] and not b["hit"]
    assert b["blind_old"]==b["blind_correct"]+b["blind_wrong"]+b["blind_unanswered"]
    census=dict(t1=len(later),learned=sum(h>=2 and bool((cuts[24]["procedures"].get(str(h))or {}).get("learner"))
                                       for t,ep,h,b,n in later),
                supported=len(saved),held=len(held),supported_w=len(held & saved.keys()),
                eligible_w=len(held & paths.keys()),probes=len(probes),no_nominee=len(probes)-len(records),
                tested=len(tested),targets=len(targets),distinct_pairs=len(offered),
                sizes=dict(Counter(str(len(w))for w,rows in paths.values())))
    return dict(counts=counts,census=census,groups=groups,rates=test,records=records,
       roster=[dict(target=y,origin=saved[y],word=word,rows=rows,source_w=y in held)
               for y,(word,rows) in sorted(paths.items())],
       originating_routes=dict(groups=baseline["groups"],census=baseline["census"]))
