"""Pilot-only opportunity census on F/X endpoints; no physical calls or new labels."""
from fkc097.operational import ProtoMindCore
from fkc097.operational.contrast import rank,close,known,opening,random_slots,Reasoner
from collections import Counter
from hashlib import sha256
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from zipfile import ZipFile
from pathlib import Path
import json,gzip
def scan(seed,arm):
    root=Path("fkc097/results")
    name=f"pilot_{seed}.zip"
    receipt=next(x for x in json.loads((root/"pilot_archive_receipts.json").read_bytes()) if x["name"]==name)
    assert sha256((root/name).read_bytes()).hexdigest()==receipt["sha256"]
    with ZipFile(root/name) as z: body=z.read(f"{seed}/{arm}.json.gz")
    h=sha256(body).hexdigest()
    assert h==receipt["members"][f"{seed}/{arm}.json.gz"]
    cp=json.loads(gzip.decompress(body))["state"];c=ProtoMindCore.from_checkpoint(cp)
    ids=c.online_theory.teids;ext=c._online_endo_state;book=c.notebook;pre=Reasoner(c)
    counts=Counter();matches=[];t=cp["completed_periods"]+1
    assert t==65 and seed==c.cfg.seed
    for _,neg,_,k in rank(c,book.ignore | book.deferred):
        counts["proposal"]+=1
        l,r,n=ext.cand_eq[k];label="==".join(k)
        if n!=1: continue
        counts["unary"]+=1
        for d in range(12):
            counts["draws"]+=1
            val=random_slots(f"query/{seed}/{t}/{label}/{d}",1,len(ids))
            pair=[close(x,val)for x in (l,r)]
            if any(known(x,ids,c.app_cache)!=None for x in pair):continue
            counts["both_missing"]+=1
            roots=[opening(x,ids,c.app_cache,c.cfg.horizon)for x in pair]
            if not all(roots):continue
            counts["both_callable"]+=1
            if roots[0][0]==roots[1][0]:continue
            counts["different"]+=1
            for s in [0,1]:
                q={"proposal":label,"ground":pair,"side":s,"pair":roots[s][0]}
                label_out=pre.screen(q)[0]
                if label_out!="UNSETTLED":
                    counts[label_out]+=1;break
                if pre.instance(q) is not None:
                    counts["instance"]+=1;break
            else:
                if pre.explain(label) is not None:counts["active"]+=1;break
                counts["open"]+=1
                matches.append([label,val,[x[0]for x in roots]])
                continue
            if label_out in ("COUNTER","OPEN","UNCHECKED"):break
    groups={}
    for key,val,roots in matches:
        positions=groups.setdefault(key,[])
        if any(tuple(pair)==tuple(candidate)for pair in roots for _,entry in positions for candidate in entry):
            continue
        positions.append([val,roots])
    counts.update(eligible_literals=len(groups),
                  with_two_distinct=sum(len(g)>=2 for g in groups.values()),
                  with_four_distinct=sum(len(g)>=4 for g in groups.values()))
    return {"seed":seed,"arm":arm,"state":h,"counts":dict(counts),"available":groups}
if __name__=="__main__":
    start=process_time();wall=perf_counter()
    found=[scan(s,m)for s in [92003,92009]for m in ["F","X"]]
    print(json.dumps({"pilot_only":found,"cpu":process_time()-start,"wall":perf_counter()-wall,"peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}))
