"""Post-hoc: did any tested true propositions escape the previous active open forward theory?
Labels not visible to selection. Check all truths, not just the registered positives."""
import json,sys,gzip
from collections import Counter
from zipfile import ZipFile
from pathlib import Path
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from fkc046.run import blob
from fkc053.verify import raw,need
from fkc083.reach import Closure,decide,full_check
from ..archive import put_atomic
from ..source import ROOT

def inspect(c):
    src=ROOT/"retrospective";t0=process_time();w0=perf_counter()
    y=json.loads((src/(c+"_diagnosis.json")).read_bytes())
    v=json.loads((ROOT/"results"/(c+"_verification.json")).read_bytes())
    signs=Counter();appearance=[]
    for hist,z in zip(y["lineages"],v["lineages"],strict=True):
        s=z["seed"];need(hist["seed"]==s,"label mismatch")
        with ZipFile(ROOT/"results"/f"FKC-093_{c}_{s}_reproof.zip") as f:
            snaps=json.loads(f.read(f"{c}-replay/{s}/I.json"))["snapshots"]
        solvers={}
        items=[]
        for item in hist["proposals"]:
            if item["truth"]!="TRUE":continue
            t=item["tests"][0]["t"]
            k=item["law"];marginal=any(x["law"]==k and x["single_marginal"] for x in z["outcome"]["formations"])
            status="unformed" if not item["registrations"] else ("marginal" if marginal else "other_formed")
            window=(t-1)//4-1
            if window not in solvers:
                solvers[window]=Closure([raw(r)for r in snaps[str(window)]["laws"]],4096,80)
            solver=solvers[window]
            path=decide(solver,k);full_check(path,k,solver.other)
            items.append({"key":k,"t":t,"epoch":(window+1)*4,"status":status,"trials":len(item["tests"]),
                          "prior_active_reach":path})
            if z["status"]=="PASSED":
                signs[status+"_"+path["status"]]+=1
                signs["trials_"+path["status"]]+=len(item["tests"])
        appearance.append({"seed":s,"locked_status":z["status"],"items":items})
    out={"cohort":c,"scope":"Exploratory. Does NOT prove actual use or absence of alternative proofs. Scores here count distinct (seed,true literal) at first test with the pre-test active forward snapshot, omitting withheld histories.",
         "counts":dict(signs),"details":appearance,"cpu_s":process_time()-t0,"wall_s":perf_counter()-w0,
         "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    path=src/(c+"_coverage.json")
    if not path.exists():put_atomic(path,blob(out)+b"\n")
    else:need(json.loads(path.read_bytes())["details"]==appearance,"coverage drift")
    print(c,dict(signs),out["cpu_s"])
if __name__=="__main__":inspect(sys.argv[1])
