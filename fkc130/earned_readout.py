"""Read only signed assignments, real event receipts, and suffix costs."""
from collections import Counter,defaultdict
from fractions import Fraction

LOTS=("scope","novelty","ordinary")
TESTS=("opportunity","steered","held","hit","increment","use","selective","matched","yield","efficiency")
DIMS=("productive","creations","steps","allocs")

def exact(value):
    return [value.numerator,value.denominator]

def _balance(bins,minimum):
    # Equal horizon weights for all three groups; never thin by realized length.
    weight={w:min(groups[g]["n"]for g in LOTS)for w,groups in bins.items()}
    mass=sum(weight.values())
    exposed=mass>=minimum
    total={g:{d:sum((Fraction(weight[w]*groups[g][d],groups[g]["n"])
                     for w,groups in bins.items() if weight[w]),Fraction())for d in DIMS}for g in LOTS}
    s=total["scope"]
    leads={g:{d:exact(s["productive"]*total[g][d]-total[g]["productive"]*s[d])
                 for d in ("steps","allocs")}for g in LOTS[1:]}
    lift=exposed and all(s["productive"]>total[g]["productive"]for g in LOTS[1:])
    eff=lift and all(total[g][d]>0 for d in ("steps","allocs")for g in LOTS)
    eff=eff and all(leads[g][d][0]>0 for d in ("steps","allocs")for g in LOTS[1:])
    return dict(weight={str(k):v for k,v in weight.items()},shared=mass,matched=exposed,lift=lift,eff=eff,leads=leads,
                sums={g:{d:exact(total[g][d])for d in DIMS}for g in LOTS})

def score(rows,events,shapes,fresh,contains,boundary,horizon,minimum):
    assert horizon==9 and minimum==2
    counts={k:0 for k in TESTS}
    groups={g:Counter()for g in LOTS}
    bins=defaultdict(lambda:{g:Counter()for g in LOTS})
    used_at=defaultdict(list);by_ep=defaultdict(list)
    for coord,event in sorted(events.items()):
        if fresh(event):
            by_ep[coord[:2]].append((coord,event))
            for operand in set(event["pre"]["pair"]):
                used_at[operand].append((coord,event))
    records=[];attempts=Counter()
    for r in rows:
        t,ep,j=r["at"];coord=(t,ep,j);pair=r["pair"]
        assert boundary<t<=boundary+8 and j>=2
        width=horizon-j;lot=r["lot"];lot_id=LOTS.index(lot)
        level,n,yes,rotated=r["bucket"]
        assert 0<=level<=3 and n>=4 and 0<=yes<=n and 0<=rotated<=n
        trust=2*yes>n
        assert (r["action"]==0)==r["applied"]==(lot=="novelty"or (lot=="scope"and trust))
        assert r["views"][lot_id]==r["action"]
        assert r["paid"][3]<=width and r["paid"][3]>=1
        m=events.get(coord)
        observed=m is not None
        if observed:assert r["applied"] and m["pre"]["pair"]==pair
        direct=bool(observed and m["status"]=="ANSWER"and m["kind"]=="DIRECT")
        correct=bool(direct and r["forecast"]==m["returned"])
        born=bool(observed and fresh(m))
        hit=born and correct
        assert not (born and not direct)
        increment=hit and not r["priority"]
        held=r["role"]=="Z"
        scope=lot=="scope";moved=scope and r["applied"]
        if lot=="novelty" and direct:
            attempts["tp"if trust and correct else "fp"if trust else "fn"if correct else "tn"]+=1
        use=None
        if hit:
            y=m["answer"]
            for target,z in used_at[y]:
                if target[:2]<=coord[:2] or contains(shapes[z["answer"]],shapes[y]):continue
                use=dict(at=list(target),pair=z["pre"]["pair"],answer=z["answer"],row=z["row"],seal=z["seal"],
                         crossed_review=target[0]>boundary+4>=t)
                break
        tally=dict(opportunity=1,steered=moved,held=held and moved,hit=scope and hit,
                   increment=scope and increment,use=scope and bool(use))
        for k,v in tally.items():counts[k]+=int(v)
        suffix=[[place[2],ev["row"],ev["answer"],ev["seal"]]for place,ev in by_ep[coord[:2]]if place[2]>=j]
        assert len(suffix)<=r["paid"][3] and (not born or suffix and suffix[0][0]==j)
        fields=dict(n=1,accepted=int(trust),held=int(held),applied=int(r["applied"]),observed=int(observed),
                    direct=int(direct),correct=int(correct),born=int(born),hit=int(hit),increment=int(increment),
                    held_hit=int(held and hit),use=int(bool(use)),review_use=int(bool(use and use["crossed_review"])),
                    productive=int(bool(suffix)),creations=len(suffix),steps=r["paid"][3],
                    allocs=sum(r["paid"][:2]),cache_hits=r["paid"][2])
        for c in (groups[lot],bins[width][lot]):c.update(fields)
        receipt=(dict(status=m["status"],kind=m["kind"],row=m["row"],answer=m["answer"],seal=m["seal"],
                      returned=m["returned"])if m is not None else None)
        records.append(dict(**r,width=width,trust=trust,receipt=receipt,flags=fields,extension=use,suffix=suffix))
    bal=_balance(bins,minimum)
    tp,fp,tn,fn=[attempts[k] for k in ("tp","fp","tn","fn")]
    assert sum(attempts.values())==groups["novelty"]["direct"]
    counts.update(selective=int(tp+tn>max(tp+fn,fp+tn)),matched=int(bal["matched"]))
    counts["yield"]=int(bal["lift"]);counts["efficiency"]=int(bal["eff"])
    assert counts["opportunity"]==len(rows) and counts["steered"]>=counts["hit"]>=counts["use"]
    assert counts["steered"]>=counts["held"] and counts["hit"]>=counts["increment"]
    assert counts["matched"]>=counts["yield"]>=counts["efficiency"]
    return dict(counts=counts,groups=groups,discrimination={k:attempts[k]for k in ("tp","fp","tn","fn")},
                widths={str(w):d for w,d in bins.items()},balance=bal,records=records)
