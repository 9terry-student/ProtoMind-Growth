"""Read only the actual pre-result record and its physical receipts.

Selector provenance is literal and positional. Neither testing a recorder on
unseen values nor calling an evaluator, even for an existing program, is allowed.
"""
from collections import Counter,defaultdict
from hashlib import sha256
import json

TESTS=tuple(["fitted","two_sided","opportunity","novel","independent","contrast","advantage","retention","repeat","use"])
LABELS=("B","E","S","U","L","R","P","X")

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
    panels={page["dual"]["cut"]:page["dual"]["panels"] for page in pages if "dual" in page}
    assert sorted(panels)==[boundary,boundary+4]
    cell={};inventory=[]
    for r in survey["inventory"]:
        cut=r["cut"];key=r["key"];version=r["versions"]["B"]
        assert (cut,key) not in cell
        learner=panels[cut][key]["cases"]["B"]["learner"]
        assert (version is None)==(learner is None)
        wires=[];both=False
        tally["cells"]+=1
        if learner is not None:
            counts["fitted"]+=1
            assert sig([learner["code"],learner.get("guard")])==version
            wires=paths(learner["code"])
            both=all(p for p,_ in wires) and {p[0] for p,_ in wires}=={0,1}
            counts["two_sided"]+=int(both)
            tally["empty_selector"]+=int(any(not p for p,_ in wires))
        history=[cache[i][:2] for i in r["rows"]]
        hs={f for f,x in history};xs={x for f,x in history}
        assert len(hs)==len(xs)==len(history)==8
        cell[cut,key]=(r,hs,xs,wires,both)
        inventory.append(dict(cut=cut,key=key,both=both,paths=wires))
    records=[];outputs={};supported=defaultdict(list)
    for c in survey["contacts"]:
        at=tuple(c["at"]);m=events[at];u=m["pre"]
        f,x=u["pair"];cut=u["review"];key=u["dual"]["key"]
        assert (cut,key,f,x)==(c["cut"],c["key"],c["f"],c["x"])
        r,hs,xs,wires,both=cell[cut,key]
        valid=m["kind"]=="DIRECT" and m["status"]=="ANSWER" and f>=2 and f!=x
        opportunity=bool(valid and f not in hs and x not in xs)
        strict=fresh(m)
        assert not strict or valid
        target=opportunity and strict
        emitted={k:w for k,(s,w) in u["dual"]["readings"].items() if s=="available"}
        hits={k for k,w in emitted.items() if valid and w==m["returned"]}
        tally["contacts"]+=1
        tally["valid"]+=int(valid)
        tally["new_L"]+=int(valid and f not in hs)
        tally["new_R"]+=int(valid and x not in xs)
        tally["strict"]+=int(strict)
        tally["target"]+=int(target)
        tally["target_two"]+=int(target and both)
        tally["target_any_B_hit"]+=int(target and "B" in hits)
        tally["target_single_path_hit"]+=int(target and "B" in hits and not both)
        for k in LABELS:
            for label,ok in (("valid",valid),("strict",strict),("target",target),("target_two",target and both)):
                if ok:
                    tally[label+"_"+k+"_"+c["statuses"][k]]+=1
                    tally[label+"_"+k+"_hit"]+=int(k in hits)
        matched=target and {"B","L","R","P"}<=emitted.keys()
        if matched:
            tally["common"]+=1
            for k in ("B","L","R","P"):
                tally["common_"+k]+=int(k in hits)
        novel=bool(target and both and "B" in hits)
        private=None
        if novel:
            private=observe(wires,(shapes[f],shapes[x]),shapes[m["answer"]],contains)
            tally["novel_no_single"]+=int(not hits.intersection(("L","R")))
            tally["novel_P_right"]+=int("P" in hits)
            tally["novel_X_right"]+=int("X" in hits)
            tally["novel_marginal"]+=int(hits=={"B"})
            tally["novel_no_rival_emission"]+=int(set(emitted)=={"B"})
        independent=bool(novel and all(private))
        # A common incorrect answer must be explicit, not just missing.
        contrast=bool(independent and matched and not hits.intersection(("L","R","P","X","E","S")))
        retention=False;parents=[]
        if novel:
            ident=r["versions"]["B"]
            if cut==boundary:
                later=cell.get((cut+4,key))
                retention=bool(later and later[0]["versions"]["B"]==ident and m["row"] in later[0]["support"])
                if retention:supported[key].append((m["row"],ident,f,x))
            else:
                parents=[i for i,v,a,b in supported.get(key,[]) if v==ident and a!=f and b!=x]
        flags=dict(opportunity=opportunity,novel=novel,independent=independent,contrast=contrast,
                   retention=retention,repeat=bool(parents),use=False)
        rec=dict(at=list(at),key=key,cut=cut,pair=[f,x],row=m["row"],answer=m["answer"],seal=m["seal"],
                 emitted=sorted(emitted),hits=sorted(hits),both=both,private=private,strict=strict,
                 valid=valid,target=target,matched=matched,parents=parents,flags=flags,later=[])
        records.append(rec)
        if novel:
            z=m["answer"]
            assert z not in outputs
            outputs[z]=rec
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
    counts["advantage"]=int(tally["common"]>=2 and tally["common_B"]>max(tally["common_"+k] for k in ("L","R","P")))
    assert counts["fitted"]>=counts["two_sided"]
    assert counts["opportunity"]>=counts["novel"]>=counts["independent"]>=counts["contrast"]
    assert counts["novel"]>=max(counts["retention"],counts["repeat"],counts["use"])
    return dict(counts=counts,census=dict(tally),positions=inventory,records=records)
