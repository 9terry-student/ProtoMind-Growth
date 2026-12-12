"""Registered verdict helper: original data and replay reports are both checksum-bound."""
import argparse,json,gzip,subprocess,sys
from hashlib import sha256
from resource import getrusage,RUSAGE_SELF
from time import process_time,perf_counter
from pathlib import Path
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need
from .source import ARMS,plan_for,source
from .score import assess
from .archive import read,put_atomic,proof_zip

def coupled(p,home,s):
    start=process_time();wall=perf_counter()
    cp,h,begin=source(p,s);docs,seal=read(p,home,s)
    folder=home/(p["cohort"]+"-replay")/str(s);aud={}
    binding={}
    for arm in ARMS:
        a=folder/(arm+".json");b=folder/(arm+".trace.json.gz")
        detail=json.loads(a.read_bytes())
        raw=gzip.decompress(b.read_bytes())
        need(detail["arm"]==arm and detail["seed"]==s and detail["binding"]==seal and detail["source"]==begin
             and detail["anchor_sha"]==h and detail["audit_bytes"]==len(raw)
             and detail["audit_sha"]==digest(json.loads(raw)) and sorted(map(int,detail["checks"]))==p["blocks"],
             "missing or inconsistent prior report")
        binding[arm]={"summary":sha256(a.read_bytes()).hexdigest(),"chronology":sha256(b.read_bytes()).hexdigest()}
        aud[arm]=detail
    outcome=assess(p,cp,docs,aud)
    end={m:{"state_digest":z["latest"],"formation_head":z["state"]["joint_review"]["tip"],
            "notebook_head":z["state"].get("inquiry",{}).get("tip"),"seed":s,"period":p["periods"]}
         for m,z in docs.items()}
    cost={}
    for m,d in docs.items():
        w=d["state"];t=p["periods"];q=d["ticks"][str(t)]
        cost[m]={**d["resource"],"extra_allocations":w["exec_allocs"]-cp["exec_allocs"],
                 "extra_steps":w["total_steps"]-cp["total_steps"],"extra_rows":len(w["app_cache"])-len(cp["app_cache"]),
                 "extra_bank":len(w["id_key"])-len(cp["id_key"]),"restores":len(d["restores"]),
                 "checkpoint_bytes":q["bytes"],"inquiry_bytes":q["inquiry_bytes"],
                 "replay_cpu_s":aud[m]["CPU_s"],"replay_wall_s":aud[m]["wall_s"],"replay_kib":aud[m]["peak_kib"]}
    result={"seed":s,"cohort":p["cohort"],"status":"PASSED","binding":seal,"replay_binding":binding,
            "anchor_sha":h,"origin":begin,"terminal":end,"outcome":outcome,"cost":cost,
            "assessment":{"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,
                          "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}}
    path=home/(p["cohort"]+"-reports")/f"{s}.json"
    put_atomic(path,blob(result)+b"\n")
    print("VERIFIED",s,outcome["votes"],outcome["base_state_equal_at_every_review"],result["assessment"],flush=True)
    return result

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path);a.add_argument("seed",type=int)
    x=a.parse_args();p=plan_for(x.cohort);need(x.seed in p["seeds"],"seed")
    target=x.home/(x.cohort+"-reports")/f"{x.seed}.json"
    if not target.exists():
        for m in ARMS:
            if not (x.home/(x.cohort+"-replay")/str(x.seed)/(m+".json")).exists():
                subprocess.run([sys.executable,"-B","-m","fkc095.replay",x.cohort,str(x.home),str(x.seed),m],check=True)
        coupled(p,x.home,x.seed)
    proof_zip(x.home,x.cohort,x.seed)
