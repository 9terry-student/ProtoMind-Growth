"""Audit two kinds of continuity solely from committed samples and cache records."""
from collections import Counter,defaultdict
from hashlib import sha256
import json

from .cache_words import certify
from .calculator_path import follow
from .use_log import classification

TESTS=tuple(["held","accessible","indirect","returned","operand","construction","another","renewed","separation","alternative","contrary","dual"])

def certificates(menu,cache,cutoffs):
    tables=certify(menu,cache,cutoffs)
    seen={tuple(row[:2]):i for i,row in enumerate(cache)}
    assert len(seen)==len(cache)
    snapshots=[]
    for t,(h,cert) in enumerate(zip(cutoffs,tables,strict=True),21):
        # Independent bounded fixed-point iteration, not layered lengths.
        best={v:(i,) for i,v in enumerate(menu,1)}
        prior=cache[:h]
        for _ in range(4):
            altered=False
            for a,b,z in prior:
                if z is None or a not in best or b not in best: continue
                w=best[a]+best[b]+(0,)
                if len(w)>9: continue
                if z not in best or (len(w),w)<(len(best[z]),best[z]):
                    best[z]=w;altered=True
            if not altered:break
        assert best.keys()==cert.keys()
        for y,(word,proof) in cert.items():
            assert type(word) is tuple and type(proof) is tuple and word==best[y]
            stack=[];n=0
            for code in word:
                assert type(code) is int and 0<=code<=len(menu)
                if code:
                    stack.append(menu[code-1]);continue
                b=stack.pop();a=stack.pop();j=proof[n];n+=1
                assert type(j) is int and 0<=j<h and seen[a,b]==j
                v=cache[j][2];assert v is not None
                stack.append(v)
            assert stack==[y] and len(proof)==n
        data=[[k,*cert[k]] for k in sorted(cert)]
        seal=sha256(json.dumps(data,separators=(",",":")).encode("ascii")).hexdigest()
        snapshots.append(dict(before=t if t<=32 else None,rows=h,sha256=seal,
                              histogram=dict(Counter(str(len(a)) for a,b in cert.values()))))
    return seen,tables,snapshots

def recipe(k,cert):
    w,rows=cert[k]
    return dict(value=k,word=list(w),proof=list(rows))

def access(y,review,tables,cutoffs,seen,order):
    offset=review-20; chain=tables[offset:]
    distances=[len(d[y][0]) for d in chain]
    assert len(distances)==33-review and max(distances)<=9
    assert distances==sorted(distances,reverse=True)
    periods=[]; slots=[]; first=None
    for i in range(offset,12):
        d=tables[i];h=cutoffs[i]
        if len(d[y][0])>7:continue
        periods.append(i+21)
        chosen=None
        for z in order[i]:
            if len(d[y][0])+len(d[z][0])+1>9:break
            if y==z:continue
            for pair in ((y,z),(z,y)):
                if pair[0]>=2 and seen.get(pair,h)>=h:
                    chosen=pair;break
            if chosen is not None:break
        if chosen is not None:
            slots.append(i+21)
            if first is None:
                first=dict(period=i+21,left=recipe(chosen[0],d),right=recipe(chosen[1],d))
    return dict(distances=distances,initial=recipe(y,chain[0]),terminal=recipe(y,chain[-1]),
                short_periods=periods,opportunity_periods=slots,example=first)

def observe(route,samples,events,trace,cuts,pages,cache,shapes,fresh,contains):
    menu=pages[20]["actions"]
    assert len(pages)==32 and all(q["actions"]==menu for q in pages[16:])
    bounds=[q["rows_before"] for q in pages[20:]]+[len(cache)]
    seen,tables,snapshots=certificates(menu,cache,bounds)
    order=[sorted(d,key=lambda k:(len(d[k][0]),k)) for d in tables]
    idx={tuple(s["at"]):s for s in samples}
    strict={a for a,m in events.items() if a[0]>=17 and fresh(m)}
    assigned={tuple(r["at"][:2])+(8,) for r in route["records"] if r["flags"]["realized"]}
    assert assigned<=idx.keys() and strict<=idx.keys()
    supported=[];source=[]
    for i,r in enumerate(route["records"]):
        b=r["flags"]
        if not b["strict"]:continue
        a=tuple(r["birth"]["at"]);m=events[a]
        assert a in assigned and a in strict and idx[a]==r["birth"]
        f,x=m["pre"]["pair"];y=m["answer"];row=m["row"]
        assert f==r["f"] and cache[row]==[f,x,y] and a[2]==8
        k=r["review"];assert k in (20,24) and a[0]<=k<a[0]+4
        assert row<bounds[k-20]
        o=dict(at=list(a),f=f,x=x,y=y,row=row,version=idx[a]["learner"],cut=k)
        if b["support"]:supported.append(o)
        source.append((i,r,o))
    def blocked(y,x,v):
        return contains(shapes[x],shapes[y]) or contains(shapes[v],shapes[y])
    followers=follow(supported,samples,events,cuts,strict,blocked,assigned)
    paths={o["row"]:a for o,a in zip(supported,followers,strict=True)}
    assert len(paths)==len(supported)
    groups={g:{l:Counter() for l in ("W","B")} for g in ("all","same","different","held")}
    unique=defaultdict(set);heads=defaultdict(set)
    records=[];counts={k:0 for k in TESTS}
    for i,r,o in source:
        b=r["flags"];lot=r["lot"];y=o["y"];f=o["f"]
        proof=access(y,o["cut"],tables,bounds,seen,order);d=proof["distances"]
        assert not b["operand"] or d[-1]<=7
        held=lot=="W" and b["effective"]
        assert b["effective"]==(b["changed"] and b["support"] and b["strict_hit"])
        path=paths.get(o["row"])
        assert (path is not None)==b["support"]
        seq=path["census"] if path else {}
        evidence={}
        if path:
            for tag,where in path["first"].items():
                pos=tuple(where);m=events[pos]
                evidence[tag]=dict(at=where,row=m["row"],answer=m["answer"],pair=m["pre"]["pair"],
                                   assigned=pos in assigned,controls=classification(idx[pos],m))
                if held and m["row"] is not None:unique["calculator_"+tag].add(m["row"])
        if held:
            for tag,v in r["earliest"].items():
                if v["row"] is not None:unique["value_"+tag].add(v["row"])
        if b["productive"] and seq.get("credited"):
            assert r["earliest"]["productive"]["at"]!=path["first"]["credited"]
        flags=dict(held=held,accessible=d[0]<=7,indirect=d[-1]>7,
                   returned=b["returned"],operand=b["operand"],construction=b["productive"],
                   another=seq.get("continuous"),renewed=seq.get("credited"),
                   separation=d[-1]>7 and seq.get("tail"),
                   alternative=seq.get("different"),contrary=seq.get("contrary"),
                   dual=b["productive"] and seq.get("credited"))
        assert set(flags)==set(TESTS)
        flags={k:held and bool(v) for k,v in flags.items()}
        for k,v in flags.items():
            counts[k]+=int(v)
            if v:heads[k].add(f)
        stats=Counter(strict=1,changed=int(b["changed"]),supported=int(b["support"]),
                      changed_supported=int(b["effective"]),short_initial=int(d[0]<=7),
                      short_terminal=int(d[-1]<=7),short_periods=len(proof["short_periods"]),
                      opportunity=int(bool(proof["opportunity_periods"])),
                      opportunity_periods=len(proof["opportunity_periods"]))
        stats.update({"value_"+k:int(b[k]) for k in ("returned","operand","contact","answered_later",
                                                    "strict_later","productive")})
        stats.update({"events_"+k:n for k,n in seq.items()})
        stats.update({"origins_"+k:int(n>0) for k,n in seq.items()})
        for label in ["all","different" if r["different"] else "same"]+(["held"] if held else []):
            groups[label][lot].update(stats)
        records.append(dict(index=i,lot=lot,different=r["different"],origin=o,access=proof,
                            path=path,first_witnesses=evidence,flags=flags))
    assert counts["held"]==route["counts"]["effective"]==groups["held"]["W"]["strict"]
    assert counts["separation"]<=min(counts["indirect"],counts["renewed"])
    assert counts["dual"]<=min(counts["construction"],counts["renewed"])
    return dict(route=route,records=records,counts=counts,groups=groups,menu=menu,snapshots=snapshots,
                unique_rows={k:sorted(v) for k,v in unique.items()},
                distinct_heads={k:sorted(heads[k]) for k in TESTS})
