"""Arithmetic only for a prospective exception survey; never execute a program here."""
from collections import Counter

TESTS=("induced","opportunity","rescue","novel","competing","gain","support","next","use")

def score(survey,events,shapes,fresh,contains,boundary):
    inventory={(r["cut"],r["f"]):r for r in survey["inventory"]}
    counts={k:0 for k in TESTS}
    tally=Counter()
    for (cut,head),r in inventory.items():
        assert cut in (boundary,boundary+4)
        tally["inventory"]+=1
        tally["eligible_error_rows"]+=r["k"]
        for tag in ("A","B","C"):
            tally[tag+"_fit"]+=int(r["versions"][tag] is not None)
        counts["induced"]+=int(r["versions"]["A"] is not None)
        for tag in ("B","C"):
            tally[tag+"_overlap"]+=r["overlap"][tag]
            tally[tag+"_same_sample"]+=int(r["overlap"][tag]==r["k"])
    outputs={}
    records=[]
    supported={}
    for contact in survey["contacts"]:
        key=tuple(contact["at"]);m=events[key];u=m["pre"];f,x=u["pair"]
        assert contact["f"]==f and contact["cut"]==u["review"]
        entry=inventory[u["review"],f]
        direct=m["status"]=="ANSWER"and m["kind"]=="DIRECT"
        note=u["residual"]["readings"]
        available={name:w for name,(status,w,_)in note.items()if status=="available"}
        hits={name for name,w in available.items()if direct and m["returned"]==w}
        valid=contact["outside"] and direct and f!=x
        incorrect=valid and "X"in available and "X"not in hits
        first=fresh(m)
        common=incorrect and first and {"A","B","C"}<=available.keys()
        rescue=incorrect and "A"in hits
        novel=rescue and first
        competition=novel and common and not ({"B","C"}&hits)
        tally["contacts"]+=1
        tally["outside"]+=int(contact["outside"])
        tally["unmasked_wrong"]+=int(incorrect)
        tally["unmasked_wrong_fresh"]+=int(incorrect and first)
        tally["matched"]+=int(common)
        for name in "ABCXRES":
            tally[name+"_emitted"]+=int(valid and name in available)
            tally[name+"_correct"]+=int(valid and name in hits)
            tally[name+"_novel"]+=int(incorrect and first and name in hits)
            tally[name+"_common"]+=int(common and name in hits)
        tally["novel_with_other_hit"]+=int(novel and len(hits)>1)
        tally["novel_same_rival"]+=int(novel and entry["versions"]["R"]==entry["versions"]["A"])
        tally["novel_opposed"]+=int(novel and any(h in available and h not in hits for h in "BCRES"))
        tally["terminal_novel"]+=int(novel and u["review"]==boundary+4)
        identity=entry["versions"]["A"]
        supporting=False
        if novel and u["review"]==boundary:
            later=inventory.get((boundary+4,f))
            same=bool(later and later["versions"]["A"]==identity and m["row"] in later["support"]["A"])
            tally["supported_even_if_primary_changed"]+=int(same)
            supporting=bool(same and entry["base"]==later["base"])
            if supporting:supported[f]=identity
        repeat=bool(novel and u["review"]==boundary+4 and f in supported and supported[f]==identity)
        flags=dict(opportunity=valid,rescue=rescue,novel=novel,competing=competition,support=supporting,
                   next=repeat,use=False)
        rec=dict(at=list(key),pair=u["pair"],row=m["row"],seal=m["seal"],answer=m["answer"],
                 hits=sorted(hits),emitted=sorted(available),direct=direct,fresh=first,
                 unmasked_wrong=incorrect,matched=common,flags=flags,later=[])
        records.append(rec)
        if novel:
            z=m["answer"]
            assert z not in outputs and identity
            outputs[z]=rec
    for key,m in sorted(events.items()):
        for z in sorted(set(m["pre"]["pair"]).intersection(outputs)):
            rec=outputs[z];at=tuple(rec["at"])
            if key[:2]<=at[:2]:continue
            productive=bool(fresh(m) and not contains(shapes[m["answer"]],shapes[z]))
            rec["later"].append(dict(at=list(key),row=m["row"],seal=m["seal"],pair=m["pre"]["pair"],
                                      answer=m["answer"],productive=productive))
            rec["flags"]["use"]|=productive
            tally["later_after_review"]+=int(productive and at[0]<=boundary+4<key[0])
    for rec in records:
        for k,v in rec["flags"].items():
            assert type(v)is bool
            counts[k]+=int(v)
    counts["gain"]=int(tally["A_common"]>max(tally["B_common"],tally["C_common"]))
    assert counts["opportunity"]>=counts["rescue"]>=counts["novel"]>=counts["competing"]
    assert counts["support"]<=counts["novel"] and counts["use"]<=counts["novel"]
    return dict(counts=counts,census=dict(tally),records=records)
