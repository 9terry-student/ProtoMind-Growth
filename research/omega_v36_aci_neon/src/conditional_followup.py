"""Registered test of independent predictive confirmation after a raw alarm."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

from common_aci import STUDY, dump, np, paired, sha
from core_aci import ContextCore, ridge
import run_context as experiment
from analyze_aci import endpoints
from world_aci import NEGATIVE, world, dictionary

CONTRACT = STUDY / "CONDITIONAL_FOLLOWUP_CONTRACT.json"


class Directional(ContextCore):
    def split(self,point,t,source):
        x,y,a = np.asarray(self.x),np.asarray(self.y),np.asarray(self.action)
        anchor, _, support = self.reference
        recent=ridge(x[t-40:t-16],y[t-40:t-16])
        keep=support[a[t-16:t]]
        xs,ys=x[t-16:t][keep],y[t-16:t][keep]
        improvement=(ys-np.clip(xs@anchor,-1,1))**2-(ys-np.clip(xs@recent,-1,1))**2
        if len(improvement)>=8 and np.mean(improvement)>max(.012, np.std(improvement,ddof=1)/np.sqrt(len(improvement))):
            return super().split(point,t,source)
        # Rejected would-be calls should not consume the post-split refractory interval.
        self.last_detection_check=next((e["detected_at"] for e in reversed(self.events)),-100)
        return None


def job(args):
    family,root,folder=args
    w=world(family,root)
    raw,y,a=experiment.stream(w)
    x=dictionary(raw)
    panels=[(dictionary(px),py) for px,py in (w.panel(t) for t in range(0,len(y),8))]
    rec={"root":root,"family":family,"n":len(y),"changes":w.changes.tolist(),"arms":{}}
    arrays={"raw":raw,"y":y,"action":a,"label_evaluator_only":w.labels}
    original=experiment.ContextCore
    try:
        for cls,name in ((ContextCore,"AwareHard"),(Directional,"DirectionalAware")):
            experiment.ContextCore=cls
            rec["arms"][name],zs=experiment.operational("AwareHard",raw,x,y,a,w,panels)
            arrays.update({f"{name}/{k}":v for k,v in zs.items()})
    finally:
        experiment.ContextCore=original
    payload=folder/f"{family}__{root}.npz"
    np.savez_compressed(payload,**arrays)
    rec["checkpoint_sha256"]=sha(payload)
    dump(payload.with_suffix(".json"),rec)
    return family,root,{a:endpoints(rec,arrays,a) for a in rec["arms"]}


if __name__=="__main__":
    spec=json.loads(CONTRACT.read_bytes())
    assert spec["roots"]==[112501,112516]
    out=STUDY/"runs"/spec["id"]
    out.mkdir(exist_ok=False)
    files=[CONTRACT,*(STUDY/"src").glob("*.py")]
    dump(out/"provenance.json",{"stage":"new_dev", "root_interval":spec["roots"],
                               "platform":sys.platform,"numpy":np.__version__,
                               "sha256":{p.name:sha(p) for p in files}})
    jobs=[(f,r,out) for f in spec["families"] for r in range(112501,112517)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(job,jobs))
    def compare(metric,fs,sign):
        d={r:[] for r in range(112501,112517)}
        for f,r,m in rows:
            if f in fs:
                d[r].append(sign*(m["AwareHard"][metric]-m["DirectionalAware"][metric]))
        return paired({r:float(np.mean(v)) for r,v in d.items()})
    keep=[f for f in spec["families"] if f not in NEGATIVE]
    checks={"false_per_k_reduction":compare("false_per_k",NEGATIVE,1),
            "recall_loss":compare("events_at_40",keep,1),
            "post_mse_harm":compare("post",keep,-1)}
    dump(out/"completion.json",{"lives":len(rows),"errors":[]})
    dump(STUDY/"reports"/f"{spec['id']}_summary.json",
         {"checks":checks,"root_rows":rows})
    print({k:(v["mean"],v["ci95"]) for k,v in checks.items()},flush=True)
