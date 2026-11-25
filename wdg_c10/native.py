"""Independent pinned Inquiry-019 sufficient-statistic assay."""
import argparse
import gzip
import json
from math import log
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation,extract,git
from wdg_c3.analyze import normalize_journal
from wdg_c7.run import launch
from wdg_c10.run import seal,h

HERE=Path(__file__).resolve().parent
PIN="66e92acf281a8a27d6ff4a8bf0766e36c38920de"
FILES=("inquiry_019/invariant.py","inquiry_014/policy.py","inquiry_010/core.py")
WORKER="wdg_c10/native_worker.py"
ROOTS=[1000281018507+193*i for i in range(12)]


def world(root,idx):
    rng=np.random.default_rng(root)
    x=np.arange(8)
    phase=rng.integers(8)
    p=.12+.76*((np.asarray([(i.bit_count()%2) for i in range(8)]) if idx%2 else ((x&1)>0)^((x&6)==6)))
    p=p[x^phase]
    different=.12+.76*((x^int(rng.integers(8)))>=4)
    y=p if idx<6 else different
    mask=int(rng.integers(8))
    p2=p[x^mask]
    source=[[[24,int(rng.binomial(24,a))] for a in r] for r in (p,p2)]
    seen=set(rng.permutation(8)[:5].tolist())
    target=[[2,int(rng.binomial(2,y[i]))] if i in seen else [0,0] for i in range(8)]
    wishes=[[16,int(rng.binomial(16,a))] for a in y]
    return source,target,wishes


def case(out,payload,idx,root):
    out.mkdir()
    ev=Evaluation("track_b_inquiry019",PIN,root,out)
    counts,target,private=world(root,idx)
    s=seal(ev,0,"counts_public_after_sampling",list(range(8)),{"strategy":"observe source and W3 fit"},
           lambda:{"source_counts":[{"world_idx":i,"rid":"R"+str(i),"arity":3,"counts":v} for i,v in enumerate(counts)],
                   "target_counts":target})
    with launch((WORKER,),WORKER,payload=payload) as (call,cost):
        check(call("boundary")!=os.readlink("/proc/self/ns/mnt"),"native namespace")
        outcome=call("infer",**s,seed=int(digest(root)[:12],16))
    values=seal(ev,1,"sealed native forecast",list(range(8)),outcome,lambda:private)
    unseen=[i for i,(n,_) in enumerate(target) if n==0]
    loss={a:sum(-values[i][1]*log(v[i])-(values[i][0]-values[i][1])*log(1-v[i]) for i in unseen)/(16*len(unseen))
          for a,v in outcome["forecast"].items()}
    return {"root":root,"status":"COMPLETED","seen_cells":8-len(unseen),"matched":idx<6,"loss":loss,"model":outcome,
            "cost":cost,"journal":ev.registry.history()}


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--receipt-dir",type=Path,required=True)
    output=cli.parse_args().receipt_dir
    output.mkdir(parents=True,exist_ok=False)
    rows={}
    with TemporaryDirectory(prefix="wdg-c10-inquiry-019-") as d:
        base=Path(d)
        payload=base/"source"
        extract(PIN,FILES,payload)
        for side in ("primary","replay"):
            folder=output/side
            folder.mkdir()
            rows[side]=[]
            for i,root in enumerate(ROOTS):
                row=case(folder/str(root),payload,i,root)
                (folder/str(root)/"result.json").write_bytes(encode(row)+b"\n")
                rows[side].append(row)
            with (HERE/f"evidence/inquiry019_{side}.json.gz").open("xb") as f:
                f.write(gzip.compress(encode(rows[side]),mtime=0))
    def science(x):
        return {k:v for k,v in x.items() if k not in ("cost","journal")},normalize_journal(x["journal"])
    parity=sum(science(a)==science(b) for a,b in zip(rows["primary"],rows["replay"],strict=True))
    avg=lambda xs:float(np.mean(list(xs)))
    means={c:{a:avg(r["loss"][a] for r in rows["primary"] if r["matched"]==same)
              for a in rows["primary"][0]["loss"]} for c,same in (("same",True),("different",False))}
    s,t=means["same"],means["different"]
    criteria={"same_gain_vs_current":s["current_only"]-s["native"]>=.05,
              "same_gain_vs_replacement":s["outside_orbit"]-s["native"]>=.05,
              "different_no_harm":t["native"]-t["current_only"]<=.05}
    meta={"pin":PIN,"file_stamps":{p:h(HERE.parent/p) for p in ("wdg_c10/native.py",WORKER,"wdg_c10/NATIVE_CONTRACT_KO.md")},
          "native_sources":{p:digest(git("show",PIN+":"+p).decode("utf-8")) for p in FILES},
          "parity":parity,"roots":len(ROOTS),"means":means,"criteria":criteria,
          "status":("SUPPORTED_DEV" if all(criteria.values()) else "FALSIFIED_DEV") if parity==len(ROOTS) else "INCONCLUSIVE",
          "verified_non_equivalent":sum(r["model"]["distance"] is not None for r in rows["primary"])}
    with (HERE/"evidence/inquiry019_summary.json").open("xb") as f:
        f.write(encode(meta)+b"\n")
    print(json.dumps(meta))


if __name__=="__main__":
    main()
