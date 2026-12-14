"""FKC-130: read only precommitted tests and selected physical receipts.

No application, prediction, alternate schedule or fit lives here. Each
physical operand can be a descendant in both roles. Roots count once.
"""
from collections import Counter,defaultdict

_KEYS=("contact","first","production","change","weighted","joined")


def summarize(bottom,register,events,cache,shapes,fresh,contains,min_slots):
    assert type(min_slots)is int and min_slots>=1
    entries={tuple(r["slot"]):r for r in register["episodes"] if r["lot"]in ("N","U")}
    assert len(entries)==len(bottom["records"])
    uses=defaultdict(list)
    for k,m in sorted(events.items()):
        f,v=m["pre"]["pair"]
        uses[f].append((k,m,"left"if f!=v else "both"))
        if f!=v:uses[v].append((k,m,"right"))

    groups=bottom["groups"]
    u,n=groups["U"],groups["N"]
    counts={k:u[k]for k in _KEYS}
    counts.update(forecast=0,extension=0,gain=0)
    sample=Counter()
    records=[]
    for leaf in bottom["records"]:
        k=tuple(leaf["slot"]);pr=leaf["point"];flag=leaf["flags"];lot=leaf["lot"]
        entry=entries[k]
        assert lot==entry["lot"] and entry["strict_source"]==leaf["strict"]
        sample[lot+"_opportunity"]+=1
        if pr is None:
            sample[lot+"_no_bottom"]+=1
            continue
        t=tuple(pr["at"])
        assert t[:2]==k
        m=events.get(t)
        typ="not_logged_uncached"if m is None else m["status"]+"_"+m["kind"]
        sample[lot+"_"+typ]+=1
        sample[lot+"_draw_"+pr["draw"]]+=1
        if not flag["change"] or lot!="U":continue
        assert fresh(m) and leaf["event"]["seal"]==m["seal"]
        f,v=pr["pair"];a,p=entry["source_pair"]
        _,_,born,origin,head,y=entry["source"]
        assert f==y and a==head and cache[born]==[a,p,y]
        z=m["answer"];word=m["returned"]
        sample["change_"+pr["draw"]]+=1
        rec=dict(at=list(t),origin=[born,a,p,y,origin],row=m["row"],pair=[f,v],
                 z=z,seal=m["seal"],joined=flag["joined"],draw=pr["draw"],
                 family=None,edit=None,forecast=False,later=[],extension=False)
        records.append(rec)
        item=m["pre"].get("transfer")
        if item is not None:
            assert item["birth"]==[born,a,p] and item["cut"]==m["pre"]["review"]
            status=item["status"];outputs=item["outputs"]
            assert set(status)==set(outputs)
            hits=[]
            for name,state in sorted(status.items()):
                assert (state in ("EMIT","HISTORY"))==(outputs[name]is not None)
                if outputs[name]==word:
                    hits.append(name);sample["correct_"+name]+=1
            measured=v!=a and v!=p and item["through_examples"]>=2
            emitted=measured and status["joint"]=="EMIT"
            correct=bool(emitted and "joint"in hits)
            sample["family_logged"]+=1;sample["family_eligible"]+=int(measured)
            sample["family_emitted"]+=int(emitted)
            rec["family"]=dict(examples=item["through_examples"],distinct=v not in (a,p),
                               states=status,hits=hits,emitted=emitted)
            rec["forecast"]=correct
            counts["forecast"]+=int(correct)
            e=m["pre"].get("edit")
            if e is not None:
                matches=sorted(h for h,value in e["readings"].items()if value==word)
                rec["edit"]=dict(states=e["states"],hits=matches)
                for name in matches:sample["edit_correct_"+name]+=1
        else:
            sample["family_not_logged"]+=1

        for at,child,role in uses.get(z,()):
            if at[:2]<=k:continue
            new=fresh(child)
            change=bool(new and not contains(shapes[child["answer"]],shapes[z]))
            if change:
                assert child["row"]>m["row"]
                sample["later_fresh_without_z_"+role]+=1
            rec["later"].append(dict(at=list(at),seal=child["seal"],role=role,
                        row=child["row"],answer=child["answer"],pair=child["pre"]["pair"],
                        status=child["status"],kind=child["kind"],fresh=new,change=change))
        rec["extension"]=any(x["change"]for x in rec["later"])
        counts["extension"]+=int(rec["extension"])
        sample["later_measured"]+=int(bool(rec["later"]))
        sample["later_fresh"]+=int(any(x["fresh"]for x in rec["later"]))

    assert len(records)==u["change"]
    keys=("strict","strict_steps","strict_allocs")
    num=[side["strict_productive"] for side in (u,n)]
    denominators={name:[u[name],n[name]]for name in keys}
    assert all(type(x)is int and x>=0 for d in [num,*denominators.values()]for x in d)
    margins={k:num[0]*b-num[1]*a for k,(a,b)in denominators.items()}
    eligible=bool(min(u["strict"],n["strict"])>=min_slots and
                  all(min(d)>0 for d in denominators.values()))
    counts["gain"]=int(eligible and u["change"]>0 and min(margins.values())>0)
    gain=dict(order=["U","N"],eligible=eligible,numerators=num,
              denominators=denominators,cross_margins=margins)
    return dict(counts=counts,records=records,sample=dict(sample),gain=gain)
