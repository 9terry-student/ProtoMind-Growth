"""Read only the actual pre-result record and its physical receipts.

Selector provenance is literal and positional. Neither testing a recorder on
unseen values nor calling an evaluator, even for an existing program, is allowed.
"""
from collections import Counter,defaultdict
from hashlib import sha256
import json

TESTS=("recurrent","qualified","opportunity","selective","advantage","novel","independent","contrast","repeat","use")
LABELS=("G","E","B","U","P","X")

def sig(arg):
    return sha256(json.dumps(arg,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def paths(program):
    """Each (read path, output path) in occurrence order; q is opaque."""
    pending=[(program,())];out=[]
    while pending:
        p,loc=pending.pop();op=p[0]
        if op=="q":
            assert len(p)==2
        elif op=="s":
            assert len(p)==2 and len(p[1])<=5 and all(type(i)is int and i in (0,1) for i in p[1])
            out.append([list(p[1]),list(loc)])
        else:
            assert op in ("a","l") and len(p)==(2 if op=="l" else 3)
            pending.extend((p[k+1],loc+(k,)) for k in reversed(range(len(p)-1)))
    return out

def at_path(tree,p):
    for bit in p:
        assert type(tree) is tuple and 0<=bit<len(tree)
        tree=tree[bit]
    return tree

def observe(wires,operands,answer,contains):
    # For an exact hit only. No construction of a predicted word.
    private=[[],[]]
    for i,(where,given) in enumerate(wires):
        assert where
        side=where[0];part=at_path(operands,where)
        assert part==at_path(answer,given)
        if not contains(operands[1-side],part):
            private[side].append(i)
    return private


def score(survey,events,shapes,fresh,contains,boundary,pages,cache):
    counts={k:0 for k in TESTS};tally=Counter()
    blocks={p["domain"]["cut"]:p["domain"] for p in pages if "domain" in p}
    assert sorted(blocks)==[boundary,boundary+4]
    gates={};windows={};eligible=defaultdict(list);history={};donors={}
    for cut,block in sorted(blocks.items()):
        g=block["G"];wires=paths(g["code"]) if g else []
        n,correct,rot=block["tables"][-1].get("/",[0,0,0])
        assert n==sum(row[1]=="available" for row in block["proof"])
        assert rot==correct and 0<=correct<=n
        if g:
            assert all(a for a,z in wires) and {a[0] for a,z in wires}=={0,1}
            assert len(block["donors"])>=2
            counts["recurrent"]+=1
            counts["qualified"]+=int(n>=4 and 0<correct<n)
        else:assert not n and not block["donors"]
        ident=sig(g["code"]) if g else None
        donors[cut]=set(block["donors"])
        gates[cut]=dict(code=ident,expression=(g or {}).get("code"),wires=wires,
            cells=block["donors"],early_cells=block["early"],rows=len(block["proof"]),
            available=n,true=correct,global_accept=n>=4 and 2*correct>n)
        support={r for k in donors[cut]for r in block["panels"][k]["rows"]}
        calibration={row[0] for row in block["proof"]}
        assert not support.intersection(calibration)
        history[cut]=tuple(({cache[i][a] for i in subset} for subset in
                        (support,support|calibration)for a in (0,1)))
        tally["fit_cells"]+=len(block["panels"]);tally["qual_rows"]+=len(calibration)
        tally["qual_available"]+=n;tally["qual_true"]+=correct
        tally["qual_wrong"]+=n-correct
    # Code, memberships and decisions were stored before any scored result.
    records=[];outputs={};predecessors=[]
    for c in survey["contacts"]:
        at=tuple(c["at"]);m=events[at];u=m["pre"];note=u["domain"]
        f,x=u["pair"];cut=u["review"];key=note["key"]
        assert (cut,key,f,x)==(c["cut"],c["key"],c["f"],c["x"])
        assert key not in donors[cut]
        valid=bool(m["kind"]=="DIRECT" and m["status"]=="ANSWER" and f>=2 and f!=x)
        strict=fresh(m);assert not strict or valid
        emitted={k:w for k,(s,w) in note["readings"].items() if s=="available"}
        hits={k for k,w in emitted.items() if valid and w==m["returned"]}
        level,n,true,rot=note["bucket"]
        accept=2*true>n
        assigned=dict(learned=accept,rotated=2*rot>n,global_rate=gates[cut]["global_accept"],
                      always=True,never=False)
        ok="G" in hits
        opportunity=bool(valid and "G" in emitted and n>=4)
        source_f,source_x,either_f,either_x=history[cut]
        unfamiliar=f not in source_f and x not in source_x
        detached=f not in either_f and x not in either_x
        if opportunity:
            eligible[cut].append((key,ok,assigned,level,at))
            for k,v in assigned.items():
                tally["scope_"+k+"_correct"]+=int(v==ok)
                tally["scope_"+k+"_admit"]+=int(v)
                tally["scope_"+k+"_hits"]+=int(v and ok)
            tally["confusion_"+("TP"if accept and ok else"FP"if accept else"FN"if ok else"TN")]+=1
            tally["level_"+str(level)]+=1
            tally["from_detail"]+=int(level<3)
            tally["scope_strict"]+=int(strict)
            tally["scope_strict_hit"]+=int(strict and ok)
            tally["scope_strict_rejected_error"]+=int(strict and not accept and not ok)
            tally["scope_strict_rejected_hit"]+=int(strict and not accept and ok)
            tally["scope_strict_false_admit"]+=int(strict and accept and not ok)
            tally["scope_out_of_source_roles"]+=int(unfamiliar)
            tally["scope_out_of_all_roles"]+=int(detached)
        tally["contacts"]+=1;tally["valid"]+=int(valid);tally["strict"]+=int(strict)
        for k in LABELS:
            for label,keep in (("valid",valid),("strict",strict),("scored",opportunity)):
                if keep:
                    tally[label+"_"+k+"_"+c["statuses"][k]]+=1
                    tally[label+"_"+k+"_hit"]+=int(k in hits)
        gate=gates[cut];private=None;parents=[]
        novel=bool(opportunity and strict and accept and ok)
        if novel:
            private=observe(gate["wires"],(shapes[f],shapes[x]),shapes[m["answer"]],contains)
            tally["novel_new_roles"]+=int(unfamiliar);tally["novel_unseen_roles"]+=int(detached)
            tally["novel_no_local"]+=int("B" not in hits)
            tally["novel_no_P"]+=int("P" not in hits)
            tally["novel_no_rival"]+=int(hits=={"G"})
            tally["novel_all_rivals_abstain"]+=int(set(emitted)=={"G"})
            tally["novel_B_and_P_absent"]+=int({"B","P"}.isdisjoint(emitted))
            tally["novel_P_explicit_wrong"]+=int("P" in emitted and "P"not in hits)
            tally["novel_local_bucket"]+=int(level<3)
        independent=bool(novel and all(private))
        if independent:
            if cut==boundary:predecessors.append((m["row"],key,gate["code"],f,x))
            else:parents=[i for i,j,v,a,b in predecessors if gate["code"]==v and j!=key and f!=a and x!=b]
        # A missing local model is not an explicit contrasting error.
        contrast=bool(independent and "P"in emitted and hits=={"G"})
        flags=dict(opportunity=opportunity,novel=novel,independent=independent,
                   contrast=contrast,repeat=bool(parents),use=False)
        rec=dict(at=list(at),cut=cut,key=key,pair=[f,x],row=m["row"],answer=m["answer"],
                 seal=m["seal"],emitted=sorted(emitted),hits=sorted(hits),
                 bucket=note["bucket"],accept=accept,rotated=assigned["rotated"],
                 valid=valid,strict=strict,unfamiliar=unfamiliar,detached=detached,
                 private=private,parents=parents,flags=flags,later=[])
        records.append(rec)
        if novel:
            z=m["answer"];assert z not in outputs;outputs[z]=rec
    for at,m in sorted(events.items()):
        for z in sorted(set(m["pre"]["pair"]).intersection(outputs)):
            rec=outputs[z];start=tuple(rec["at"])
            if at[:2]<=start[:2]:continue
            productive=bool(fresh(m) and not contains(shapes[m["answer"]],shapes[z]))
            across=bool(start[0]<=boundary+4<at[0])
            rec["later"].append(dict(at=list(at),row=m["row"],pair=m["pre"]["pair"],answer=m["answer"],
                                     seal=m["seal"],productive=productive,across=across))
            rec["flags"]["use"]|=productive
            tally["productive_across"]+=int(across and productive)
    for rec in records:
        for k,v in rec["flags"].items():
            assert type(v) is bool
            counts[k]+=int(v)
    for cut in gates:
        rows=eligible[cut];pos={k for k,h,a,l,c in rows if a["learned"] and h}
        neg={k for k,h,a,l,c in rows if not a["learned"] and not h}
        selective=bool(pos and neg and len(pos|neg)>1)
        decisions={k:sum(a[k]==h for _,h,a,l,c in rows)
                   for k in ("learned","rotated","global_rate","always","never")}
        windows[cut]=dict(n=len(rows),keys=len({k for k,h,a,l,c in rows}),
                  positives=sorted(pos),negatives=sorted(neg),selective=selective,correct=decisions)
        counts["selective"]+=int(selective)
    # One paired discrimination vote per lineage; pool both windows including unfavorable ones.
    baseline=max(tally["scope_"+k+"_correct"] for k in ("rotated","global_rate","always","never"))
    counts["advantage"]=int(counts["selective"]>0 and tally["scope_learned_correct"]>baseline)
    assert counts["opportunity"]==sum(w["n"] for w in windows.values())
    assert counts["recurrent"]>=counts["qualified"]
    assert counts["opportunity"]>=counts["novel"]>=counts["independent"]>=counts["contrast"]
    assert counts["independent"]>=counts["repeat"] and counts["novel"]>=counts["use"]
    return dict(counts=counts,census=dict(tally),gates=gates,windows=windows,records=records)
