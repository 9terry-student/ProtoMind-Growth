"""Join signed observations, not predictions on fabricated or replayed inputs."""
from collections import Counter,defaultdict

TESTS=("revision","maintenance","exposure","shield","coverage","correction",
       "advantage","absorption","extension","crossing")

def score(survey,events,shapes,fresh,contains,boundary):
    end=boundary+8
    counts={k:0 for k in TESTS}
    totals=Counter()
    cases={}
    volume=defaultdict(list)
    for anchor in survey["cases"]:
        R,f=anchor["origin"],anchor["f"]
        assert R in (boundary-4,boundary,boundary+4,end)and f>=2 and (R,f)not in cases
        assert anchor["rows"] and anchor["old"]!=anchor["new"]
        stop=anchor["through"];inactive=anchor["retired"]
        assert R<=stop<=end and inactive==(None if stop==end else stop+4)
        has_time=R<end
        held=stop>=R+4
        window=held and R+4<end
        counts["revision"]+=int(has_time)
        counts["maintenance"]+=int(window)
        totals["terminal_revision"]+=int(not has_time)
        totals["maintenance_terminal_only"]+=int(held and R+4==end)
        totals["revision_"+("code"if anchor["code_change"]else "guard")]+=int(has_time)
        totals["eligible_"+("code"if anchor["code_change"]else "guard")]+=int(window)
        totals["objections"]+=len(anchor["rows"])
        totals["objections_supported"]+=len(anchor["support"])
        totals["objections_adverse"]+=len(anchor["adverse"])
        cases[R,f]=(anchor,window)
    records=[];results=[];outputs={}
    for entry in survey["contacts"]:
        at=tuple(entry["at"]);m=events[at];pre=m["pre"]
        R,f=entry["origin"],entry["f"];anchor,window=cases[R,f]
        cut=pre["review"];note=pre["contrast"];read=note["readings"]
        assert cut==note["through"]==entry["cut"] and anchor["through"]>=cut>=R
        assert anchor["old"]==read["old"][2]and anchor["new"]==read["curr"][2]
        assert entry["held"]==(cut>=R+4)
        if entry["held"]:assert window
        assert pre["pair"][0]==f and boundary<at[0]<=end
        direct=m["status"]=="ANSWER"and m["kind"]=="DIRECT"
        valid=direct and entry["distinct"]
        exposed=entry["held"] and valid
        new=fresh(m)
        hits=sorted(name for name,value in read.items()
                    if direct and value[0]=="available"and value[1]==m["returned"])
        emit={k for k,v in read.items()if v[0]=="available"}
        both={"curr","old"}<=emit
        diff=both and read["curr"][1]!=read["old"][1]
        if both and not anchor["code_change"]:assert not diff
        win="curr"in hits and "old"not in hits
        loss="old"in hits and "curr"not in hits
        active_stage="retained_"if entry["held"]else "immediate_"
        totals[active_stage+"selected"]+=1
        totals[active_stage+"distinct"]+=int(entry["distinct"])
        totals[active_stage+"direct_distinct"]+=int(valid)
        totals[active_stage+"fresh_distinct"]+=int(new and entry["distinct"])
        totals[active_stage+"paired_hit_gain"]+=int(valid and both and win)
        totals[active_stage+"paired_hit_loss"]+=int(valid and both and loss)
        flags={"exposure":bool(exposed),"shield":False,"coverage":False,"correction":False,
               "absorption":False,"extension":False,"crossing":False}
        if exposed:
            old,newer=read["old"][0],read["curr"][0]
            totals["transition_"+old+"_"+newer]+=1
            totals["paired"]+=int(both);totals["difference"]+=int(diff)
            totals["paired_fresh"]+=int(new and both)
            totals["difference_fresh"]+=int(new and diff)
            totals["reverse"]+=int(new and both and loss)
            totals["wrong_shield"]+=int(newer=="outside"and "old"in hits)
            totals["bad_expansion"]+=int("curr"in emit and "old"not in emit and "curr"not in hits)
            totals["correct_expansion"]+=int("curr"in hits and "old"not in emit)
            totals["correct_contraction"]+=int("old"in hits and "curr"not in emit)
            totals["guard_change_exposure"if not anchor["code_change"]else "code_change_exposure"]+=1
            flags["shield"]=newer=="outside"and old=="available"and "old"not in hits
            flags["coverage"]=new and "curr"in hits and "old"not in emit
            flags["correction"]=new and both and win
            flags["absorption"]=flags["correction"] and entry["next_support"]
            if flags["correction"]:
                assert anchor["code_change"] and diff
                totals["alternative_success"]+=int(any(k in hits for k in ("early","rival","single")))
                totals["all_other_emit"]+=int(len(emit)==5)
                totals["censored_crossing"]+=int(flags["absorption"] and cut+4==end)
        rec=dict(at=list(at),row=m["row"],pair=pre["pair"],seal=m["seal"],direct=direct,
                 fresh=new,hits=hits,emitted=sorted(emit),difference=diff,flags=flags,later=[])
        volume[R,f].append(rec)
        records.append(rec)
        if flags["correction"]:
            z=m["answer"];assert z not in outputs
            outputs[z]=(at,cut+4,rec)
    for k,m in sorted(events.items()):
        for z in sorted(set(m["pre"]["pair"]).intersection(outputs)):
            at,next_cut,rec=outputs[z]
            if k[:2]<=at[:2]:continue
            valid=bool(fresh(m) and not contains(shapes[m["answer"]],shapes[z]))
            cross=valid and rec["flags"]["absorption"] and k[0]>next_cut
            rec["later"].append(dict(at=list(k),row=m["row"],pair=m["pre"]["pair"],
                seal=m["seal"],answer=m["answer"],extension=valid,crossing=cross))
            rec["flags"]["extension"]|=valid;rec["flags"]["crossing"]|=cross
    for key,(anchor,window) in sorted(cases.items()):
        v=volume[key];n=Counter()
        for row in v:
            for label,ok in row["flags"].items():
                assert type(ok)is bool
                counts[label]+=int(ok);n[label]+=int(ok)
        for k in n:totals["origins_"+k]+=int(n[k]>0)
        totals["retained_without_contact"]+=int(window and not any(
            t["at"][0]>key[0]+4 for t in v))
        totals["retained_without_exposure"]+=int(window and not n.get("exposure"))
        results.append(dict(origin=key[0],f=key[1],window=window,selected=len(v),credited=dict(n)))
    counts["advantage"]=int(counts["correction"]>totals["reverse"])
    assert counts["maintenance"]<=counts["revision"]
    assert counts["exposure"]>=counts["correction"]>=counts["absorption"]>=counts["crossing"]
    assert counts["correction"]>=counts["extension"]>=counts["crossing"]
    assert counts["exposure"]>=sum(counts[k]for k in ("correction","coverage","shield"))
    assert counts["correction"]<=totals["difference_fresh"]
    assert totals["retained_without_exposure"]+totals["origins_exposure"]==counts["maintenance"]
    return dict(counts=counts,census=dict(totals),origins=results,records=records)
