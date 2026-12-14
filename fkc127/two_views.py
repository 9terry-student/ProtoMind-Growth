"""Measure actual advance forecasts, not alternate trajectories or performed inversions."""
from collections import Counter,defaultdict

TESTS=("induced","opportunity","novel","contrast","repair","gain","support","next","use")

def score(survey,events,shapes,fresh,contains,boundary):
    inventory={(r["cut"],r["axis"],r["key"]):r for r in survey["inventory"]}
    counts={k:0 for k in TESTS}
    tally=Counter()
    for (cut,axis,key),r in inventory.items():
        assert cut in (boundary,boundary+4) and axis in ("H","V")
        tally[axis+"_inventory"]+=1
        for tag,version in r["versions"].items():
            tally[tag+"_fit"]+=int(version is not None)
        counts["induced"]+=int(axis=="V" and r["versions"]["V"] is not None)
    outputs={};records=[]
    supported=defaultdict(list)
    for contact in survey["contacts"]:
        key=tuple(contact["at"]);m=events[key];u=m["pre"];f,x=u["pair"]
        cut=u["review"]
        assert (contact["f"],contact["x"],contact["cut"])==(f,x,cut)
        both=contact["h"] and contact["v"]
        direct=m["status"]=="ANSWER"and m["kind"]=="DIRECT"
        readings=u["axes"]["readings"]
        emitted={name:w for name,(status,w)in readings.items()if status=="available"}
        hits={name for name,w in emitted.items()if direct and m["returned"]==w}
        valid=direct and f>=2 and f!=x
        first=fresh(m)
        opportunity=both and valid
        shared=opportunity and first
        common=shared and "H" in emitted and "V" in emitted
        novel=shared and "V" in hits
        opposed=novel and "H" in emitted and "H" not in hits
        contrast=opposed and not hits.intersection(("E","S"))
        repair=novel and "X" in emitted and "X" not in hits
        tally["contacts"]+=1
        tally["both"]+=int(both)
        tally["shared_fresh"]+=int(shared)
        tally["common"]+=int(common)
        tally["novel_opposed"]+=int(opposed)
        tally["novel_agree"]+=int(novel and "H" in hits)
        tally["novel_H_silent"]+=int(novel and "H" not in emitted)
        tally["novel_P_hit"]+=int(novel and "P" in hits)
        tally["novel_no_others"]+=int(novel and len(hits)==1)
        tally["repair_P_wrong"]+=int(repair and "P" in emitted)
        tally["repair_P_silent"]+=int(repair and "P" not in emitted)
        for name in "VESHGJPX":
            tally[name+"_all_eligible"]+=int(valid and name in emitted)
            tally[name+"_all_fresh_hit"]+=int(valid and first and name in hits)
            tally[name+"_emitted"]+=int(opportunity and name in emitted)
            tally[name+"_correct"]+=int(opportunity and name in hits)
            tally[name+"_fresh_emit"]+=int(shared and name in emitted)
            tally[name+"_novel"]+=int(shared and name in hits)
            tally[name+"_common"]+=int(common and name in hits)
        for k in ("E","S"):
            tally["contrast_"+k+"_opposed"]+=int(contrast and k in emitted)
            tally["contrast_"+k+"_silent"]+=int(contrast and k not in emitted)
        tally["terminal_novel"]+=int(novel and cut==boundary+4)
        if both:
            h=inventory[cut,"H",f];v=inventory[cut,"V",x]
            assert set(h["rows"]).isdisjoint(v["rows"])
        support=repeat=False
        parents=[]
        if novel:
            ident=v["versions"]["V"]
            assert ident and m["row"] is not None
            if cut==boundary:
                later=inventory.get((boundary+4,"V",x))
                tally["still_selected"]+=int(later is not None)
                tally["still_sampled"]+=int(bool(later and m["row"]in later["rows"]))
                tally["same_version"]+=int(bool(later and later["versions"]["V"]==ident))
                support=bool(later and later["versions"]["V"]==ident and m["row"] in later["support"])
                if support:supported[x].append((ident,f,m["row"]))
            else:
                parents=[r for prior,other,r in supported.get(x,[]) if ident==prior and other!=f]
                repeat=bool(parents)
        flags=dict(opportunity=opportunity,novel=novel,contrast=contrast,repair=repair,
                   support=support,next=repeat,use=False)
        rec=dict(at=list(key),pair=u["pair"],row=m["row"],seal=m["seal"],answer=m["answer"],
                 hits=sorted(hits),emitted=sorted(emitted),direct=direct,fresh=first,matched=common,
                 flags=flags,parents=parents,later=[])
        records.append(rec)
        if novel:
            z=m["answer"]
            assert z not in outputs
            outputs[z]=rec
    for key,m in sorted(events.items()):
        for z in sorted(set(m["pre"]["pair"]).intersection(outputs)):
            rec=outputs[z];at=tuple(rec["at"])
            if key[:2]<=at[:2]:continue
            productive=bool(fresh(m) and not contains(shapes[m["answer"]],shapes[z]))
            across=bool(at[0]<=boundary+4<key[0])
            rec["later"].append(dict(at=list(key),row=m["row"],seal=m["seal"],pair=m["pre"]["pair"],
                                      answer=m["answer"],productive=productive,across=across))
            rec["flags"]["use"]|=productive
            tally["later_after_review"]+=int(productive and across)
    for rec in records:
        for k,v in rec["flags"].items():
            assert type(v)is bool
            counts[k]+=int(v)
    counts["gain"]=int(tally["V_common"]>tally["H_common"])
    assert counts["opportunity"]>=counts["novel"]>=max(counts["contrast"],counts["repair"])
    assert counts["support"]<=counts["novel"] and counts["use"]<=counts["novel"]
    assert tally["contrast_E_silent"]+tally["contrast_E_opposed"]==counts["contrast"]
    return dict(counts=counts,census=dict(tally),records=records)
