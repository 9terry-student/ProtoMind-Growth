"""One pass over original signed contacts. Do not execute any calculator."""
from collections import Counter, defaultdict

TESTS=("eligible","forecast","first","handoff","double","transform","bypass","trusted","held","beyond","dispute","use")
CHAINS=("G","E","P","X")

def _trusted(scope):
    if scope is None:return False
    level,n,right,_=scope[2]
    return level>=0 and n>=4 and 2*right>n

def _stamp(m):
    if m is None:return None
    return dict(pair=m["pre"]["pair"],status=m["status"],kind=m["kind"],
                answer=m["answer"],returned=m["returned"],row=m["row"],seal=m["seal"])


def score(rows,events,pages,shapes,fresh,contains,b):
    counts={k:0 for k in TESTS}
    physical=Counter();overlap=Counter();later=defaultdict(list)
    controls={k:Counter()for k in CHAINS}
    records=[];physical_pairs=[]
    for at,event in sorted(events.items()):
        if fresh(event):
            for operand in set(event["pre"]["pair"]):
                later[operand].append((at,event))
    for v in rows:
        at=tuple(v["at"]);t,ep,j=at
        m=events[at];f,x=v["pair"];g=v["g"];read=v["readings"]
        assert v["seal"]==m["seal"] and [f,x]==m["pre"]["pair"] and g==m["pre"]["g"]
        assert b<t<=b+8 and f>=2 and x!=f and g>=2
        route=pages[t-b-1]["turns"][ep-1]
        assert route[j]==0
        tail=j+1<len(route)
        choice=route[j+1] if tail else None
        second=events.get((t,ep,j+1))
        answered=m["status"]=="ANSWER"
        if second:
            # The stack only carries Y if the first contact really answered.
            assert answered and choice==0
            assert second["pre"]["pair"]==[g,m["answer"]]
            assert second["pre"]["before"]>=m["after"]
            if second["row"] is not None:assert second["row"]>m["row"]
        new1=bool(fresh(m))
        direct2=bool(second and second["status"]=="ANSWER"and second["kind"]=="DIRECT")
        pair=bool(new1 and fresh(second))
        if pair:
            assert direct2 and m["answer"]!=second["answer"]
        physical.update(answered=int(answered),new_first=int(new1),remaining=int(tail),
                        next_apply=int(choice==0),observed=int(bool(second)),
                        direct=int(direct2),strict_pair=int(pair),same_head=int(g==f))
        # Inventory every strict pair, not just those G agreed with.
        sound={};present={};absent={};hit1={}
        for k in CHAINS:
            a,c=read[k+"1"],read[k+"2"]
            out=controls[k]
            present[k]=a[0]==c[0]=="available"
            absent[k]=present[k] and a[2] and c[2] and a[1]!=c[1]
            hit1[k]=new1 and a[0]=="available" and a[1]==m["returned"]
            sound[k]=pair and hit1[k] and present[k] and c[1]==second["returned"]
            out["seen_syntax_match"]+=int(sound[k] and not absent[k])
            out["first_emitted"]+=int(a[0]=="available")
            out["first_"+a[0]]+=1;out["second_"+c[0]]+=1
            out["emitted"]+=int(present[k]);out["absent_pair"]+=int(absent[k])
            out["hit_first"]+=int(hit1[k])
            if pair:
                out["strict_pair"]+=1
                out["emitted_on_pair"]+=int(present[k])
                out["right"]+=int(sound[k])
                out["silent"]+=int(not present[k])
                out["wrong"]+=int(present[k] and not sound[k])
        if pair:
            physical_pairs.append(list(at))
            overlap["all_emitted"]+=int(all(present.values()))
            overlap["all_correct"]+=int(all(sound.values()))
            for k in CHAINS[1:]:
                tag=("both" if sound[k] and sound["G"] else "G_only" if sound["G"] else
                     "other_only" if sound[k] else "neither")
                overlap[k+"_"+tag]+=1
                if present[k] and present["G"]:overlap[k+"_joint_"+tag]+=1
        double=sound["G"] and absent["G"]
        first=bool(absent["G"] and hit1["G"])
        handoff=first and direct2
        assert double==(handoff and pair and read["G2"][1]==second["returned"])
        y=m["answer"];z=second["answer"] if second else None
        transform=double and not contains(shapes[z],shapes[y])
        bypass=transform and all(read[label][0]=="available"and read[label][1]!=second["returned"]
                                 for label in ("SKIP","HEAD"))
        trusted=double and _trusted(v["first"]) and _trusted(v["second"])
        held=double and v["first"][1]==v["second"][1]=="Z"
        beyond=double and not (sound["P"] or sound["X"])
        dispute=beyond and present["P"]
        use=None
        if double:
            for where,m3 in later[z]:
                if where[:2]<=at[:2] or contains(shapes[m3["answer"]],shapes[z]):continue
                use=dict(at=list(where),call=_stamp(m3),crossed_review=where[0]>b+4>=t)
                break
            overlap["crossed_review_use"]+=int(bool(use and use["crossed_review"]))
            overlap["g_equal_f"]+=int(g==f)
            overlap["second_last_slot"]+=int(j+1==8)
            overlap["distinct_keys"]+=int(v["first"][0]!=v["second"][0])
        flags=dict(eligible=True,forecast=absent["G"],first=first,handoff=handoff,
                   double=double,transform=transform,bypass=bypass,trusted=trusted,
                   held=held,beyond=beyond,dispute=dispute,use=bool(use))
        assert tuple(flags)==TESTS and all(type(w)is bool for w in flags.values())
        for k,w in flags.items():counts[k]+=int(w)
        records.append(dict(**v,initial=_stamp(m),following=_stamp(second),
                            next_action=choice,first_new=new1,strict_pair=pair,
                            sound=sound,emitted=present,flags=flags,use=use))
    assert counts["eligible"]==len(rows)
    assert counts["double"]+controls["G"]["seen_syntax_match"]==controls["G"]["right"]
    assert len(physical_pairs)==physical["strict_pair"]
    return dict(counts=counts,records=records,physical=physical,strict_pairs=physical_pairs,
                controls=controls,overlap=overlap)
