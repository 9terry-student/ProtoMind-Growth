"""Independent self-running candidate and stock; separately instrumented research controls."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter,process_time
from types import SimpleNamespace

from fkc046.run import blob, config
from fkc047.observe import digest
from fkc047.run import load,save
from fkc054.live import Side,native_taps
from fkc054 import policy as P
from fkc055.coverage import SharedScheduled,rebind
from fkc057.review import Repaired
from fkc072.run import Provenance
from protomind_core.core import ProtoMindCore
from .source import ARMS,ROOT,plan_for


class Blind(SharedScheduled):
    """Disconnected research control. No instance of this class is part of C."""
    def __init__(self,core,side,arm,plan,sink,quotas):
        super().__init__(core,side,arm,plan,sink)
        self.quotas=quotas

    def __call__(self,sr,bal,**kw):
        p=self.core.completed_periods+1
        seed=self.core.cfg.seed
        # Only the total number of charged evaluations at this tick crosses arms.
        self.plan={**self.plan,"visits":self.quotas[str(p)]}
        def blind(edges,roots,domain,held):
            if not roots:return []
            return sorted(held,key=lambda k:(sha256(f"{seed}/{p}/{k}".encode()).digest(),k))
        lens=SimpleNamespace(classify=P.classify,Scheduled=SimpleNamespace(
            __call__=rebind(P.Scheduled.__call__,component=blind)))
        return rebind(SharedScheduled.__call__,P=lens)(self,sr,bal,**kw)


def observed(plan,seed,mode,quotas):
    start,wall=process_time(),perf_counter()
    arm="native" if mode=="observed" else "relational"
    core=ProtoMindCore(config(plan,seed,"ERE"))
    ident={"cohort":plan["cohort"],"seed":seed,"plan_digest":digest(plan)}
    side=Side(core)
    rec=Provenance(core,plan,arm,seed)
    rec.setup={"pre_core":digest(core.checkpoint()),"pre_side":digest(side.checkpoint()),
               "start_period":0,"previous_state":core.state_digest()}
    rows={};snapshots={};steps={};summaries={}
    if mode=="Q":
        policy=Blind(core,side,arm,plan,rows.__setitem__,quotas)
    else:
        policy=Repaired(core,side,arm,plan,rows.__setitem__)
    core.revise_knowledge_state=policy
    with native_taps(side):
        for end in range(4,plan["periods"]+1,4):
            z=rec.series(end,ident)
            steps.update(z["step_times"]);snapshots[end]=z["state_digest"]
            summaries[end]=z["total"]
    z["step_times"]=steps
    z["total"]={"cpu_s":sum(x["cpu_s"] for x in summaries.values()),
                "wall_s":sum(x["wall_s"] for x in summaries.values())}
    final=z.pop("final_checkpoint")
    op=side.checkpoint()
    cp={"identity":ident,"arm":arm,"start_period":0,"end_period":plan["periods"],
        "final_checkpoint":final,"side_checkpoint":op,
        "state_digest":z["state_digest"],"side_digest":digest(op)}
    z.update(relations=rows,engine=mode)
    return {"mode":mode,"cp":cp,"trace":z,"snapshots":snapshots,"quotas":quotas,
            "resource":{"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,
                        "peak_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "period_cpu_s":sum(t["cpu_s"] for t in steps.values())}}


def path_of(d,m):
    return d/(m+".json.gz")


def go(p,seed,d,mode):
    if seed not in p["seeds"] or mode not in ARMS:raise ValueError("wrong seed or arm")
    d.mkdir(exist_ok=True,parents=True)
    path=path_of(d,mode)
    if path.exists():
        doc=load(path)
        if doc["mode"]!=mode or len(doc["snapshots"])!=p["periods"]//4:raise ValueError("partial run")
        print("reused completed",mode,seed,flush=True)
        return
    if mode in ("C","resume","N"):
        cfg=config(p,seed,"ERE").to_dict()
        subprocess.run([sys.executable,"-BS",str(ROOT/"standalone.py"),mode,str(path.resolve())],
                       env={**os.environ,"PYTHONPATH":"","PYTHONHASHSEED":"0"},check=True,input=blob(cfg))
    else:
        quotas={}
        if mode=="Q":
            r=load(path_of(d,"R"))
            quotas={t:len(q["visits"]) for t,q in r["trace"]["relations"].items()}
        out=observed(p,seed,mode,quotas)
        save(path,out)
        print(mode,seed,len(out["snapshots"]),out["resource"],flush=True)


def run(p,root,seed):
    d=root/str(seed)
    for m in ARMS:
        path=path_of(d,m)
        if m in ("observed","R","Q") and not path.exists():
            subprocess.run([sys.executable,"-B","-m","fkc092.run",p["cohort"],str(root),str(seed),"--mode",m],check=True)
        else:go(p,seed,d,m)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("cohort");a.add_argument("root",type=Path);a.add_argument("seed",type=int);a.add_argument("--mode")
    x=a.parse_args();p=plan_for(x.cohort)
    if x.mode:go(p,x.seed,x.root/str(x.seed),x.mode)
    else:run(p,x.root,x.seed)
