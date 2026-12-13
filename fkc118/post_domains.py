"""Optional original-ledger scope counts, never a reproduction or ballot.
Only the current signed-support and guard records of already assessed models.
No alternative program is executed or fitted. No inputs are generated.
"""
from pathlib import Path
from hashlib import sha256,file_digest
from collections import Counter
import gzip,json,resource,time

proof=Path("fkc118/results/confirmatory_verification.json")
base=Path("../fkc118-machine/confirmatory")

def pages(f):
    # Isolate the current inquiry pages, before the archived predecessor.
    marker=b'"scheme":"pure-sk/calculation-questions/1"'
    after=b'],"prior":{"header":'
    start=stop=-1;buf=bytearray()
    with gzip.open(f,"rb") as g:
        for block in range(192):
            new=g.read(1<<20)
            if not new:break
            buf.extend(new)
            q=buf.find(marker)
            if q<0:continue
            i=buf.find(b'"pages":[',q)
            if i<0:continue
            j=buf.find(after,i)
            if j<0:continue
            start=i+len(b'"pages":[');stop=j
            break
        else:raise ValueError("inquiry prefix cap")
    assert 0<start<stop<len(buf)
    # Individual signed pages, never earlier trajectories or full state.
    del buf[stop:];del buf[:start]
    content=buf.decode('utf8');del buf
    p=0;reader=json.JSONDecoder()
    for t in range(345,361):
        m,p=reader.raw_decode(content,p)
        if t!=360:
            assert content[p]==","
            p+=1
        else:assert p==len(content)
        assert m["period"]==t and m["cut"]==(t-1)//4*4
        yield m

def inspect(seed,questions):
    root=base/str(seed);f=root/"D.json.gz"
    with f.open("rb")as src:h=file_digest(src,"sha256").hexdigest()
    assert json.loads((root/"D.seal").read_bytes())==dict(bytes=f.stat().st_size,sha256=h)
    totals=Counter();heads=set();by_cut=[];examples={}
    targets={(q["cut"],option[1]) for q in questions for option in q["options"]}
    offered=[]
    for page in pages(f):
        t=page["period"]
        if t not in (348,352,356):continue
        z=Counter()
        for head,case in page["review"]["procedures"].items():
            first=case["learner"];second=case["rival"]
            if not second:continue
            heads.add(head)
            z["retained_pairs"]+=1
            a,b=first["guard"],second["guard"]
            overlap=set(first["support"]).intersection(second["support"])
            state=relation(a,b)
            assert not overlap or state not in ("same_slot_conflict","path_conflict")
            z[state]+=1
            z["one_or_both_unguarded"]+=int(not a or not b)
            z["overlap"]+=bool(overlap)
            z["both_covered"]+=int(bool(overlap)and len(overlap)==len(first["support"])==len(second["support"]))
            z["one_contains_other"]+=int(len(overlap)==len(second["support"]))
            z["overlap_multiple"]+=int(len(overlap)>=2)
            z["overlap_rows"]+=len(overlap)
            z["equal_cardinality"]+=int(len(first["support"])==len(second["support"]))
            z["same_guard"]+=int(a==b)
            z["competing"]+=sum(int(w[5]>0)for w in case["assessed"])
            if (t,int(head))in targets:
                offered.append(dict(head=int(head),cut=t,guards=[a,b],code=[first["code"],second["code"]],
                              generators=[first["pair"],second["pair"]],common=sorted(overlap),
                              sizes=[len(first["support"]),len(second["support"])]))
            if state not in examples:
                examples[state]=dict(head=head,cut=t,guards=[a,b],generators=[first["pair"],second["pair"]],
                                 sizes=[len(first["support"]),len(second["support"])],common=sorted(overlap)[:3])
        totals.update(z)
        by_cut.append([t,dict(z)])
    totals["heads"]=len(heads)
    return dict(seed=seed,sha256=h,counts=totals,by_cut=by_cut,examples=examples,
                offered=offered)

def relation(a,b):
    if not a or not b:return "open_side"
    if a==b:return "same_test"
    p,u=a;q,v=b
    if p==q:return "same_slot_conflict"
    if len(p)>len(q):p,q,u,v=q,p,v,u
    if q[:len(p)]==p:
        if u>=0 or q[len(p)]>=-u:return "path_conflict"
    return "no_syntactic_exclusion"

if __name__=="__main__":
    start=time.process_time();doc=json.loads(proof.read_bytes())
    assert doc["complete"]and not doc["reproduced"]
    observed=[inspect(x["seed"],x["histories"]["D"]["questions"]) for x in doc["lineages"]]
    assert [q["counts"]["retained_pairs"]for q in observed]==[r["counts"]["available_heads"]for r in doc["lineages"]]
    print(json.dumps(dict(label="POST_BALLOT_GUARD_CENSUS",voting=False,
        closed_sha256=sha256(proof.read_bytes()).hexdigest(),observed=observed,
        cpu_s=time.process_time()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True))
