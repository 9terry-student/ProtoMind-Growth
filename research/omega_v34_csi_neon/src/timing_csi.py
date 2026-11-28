"""CPU profiling at a scale that resolves the Windows process clock."""
from concurrent.futures import ProcessPoolExecutor
import json
import time

from common_csi import BKU, STUDY, dump, roots, run_path, seed
import numpy as np

from linear_csi import ARMS, CHECKS, D, adapt, data, fit_sources

SETUP=STUDY/"TIMING_CONTRACT.json"
REPEATS=48


def job(row):
    root,shared=row["root"],row["shared"]
    assert root in roots("replication")
    rng=np.random.default_rng(seed("csi-linear-world",root,shared))
    u=np.linalg.qr(rng.normal(size=(D,D)))[0]
    rank=2 if shared else D
    latent=lambda:u[:,:rank]@rng.normal(0,1/np.sqrt(rank),rank)
    source=[data(rng,latent(),48) for _ in range(10)]
    tasks=[]
    for i in range(48):
        coef=latent()
        x,y=data(rng,coef,32)
        val=[data(rng,coef,8) for _ in CHECKS]
        _=data(rng,coef,128,True)
        tasks.append((x,y,val))
    out={}
    grouped={a:0. for a in ARMS}
    begin=time.process_time()
    for _ in range(REPEATS):
        models,cost,meta=fit_sources(source,root)
        assert meta==row["selection"]
        for a,v in cost.items():
            grouped[a]+=v
    elapsed=time.process_time()-begin
    for name in ARMS:
        m=models[name]
        original=row["arms"][name]["tasks"]
        tick=time.process_time()
        for _ in range(REPEATS):
            for idx,(x,y,val) in enumerate(tasks):
                above=False
                found=False
                for j,k in enumerate(CHECKS):
                    h=adapt(m,x[:k],y[:k])
                    u,v=val[j]
                    passing=float(np.square(u@h-v).mean())<=.035
                    if above and passing:
                        found=True
                        break
                    above=passing
                assert k+8*(j+1)==original[idx]["observations"] and found==(not original[idx]["censored"])
        dt=time.process_time()-tick
        out[name]={"source_cpu_per_life":grouped[name]/REPEATS,"target_cpu_per_life":dt/REPEATS,
                   "fit_passes":REPEATS,"fixed_stop_replay_exact":True}
    return {"root":root,"shared":shared,"profiles":out,"source_full_pass_process_cpu":elapsed,
            "process_clock_resolution":time.get_clock_info("process_time").resolution}


if __name__=="__main__":
    path=run_path("csiTiming004","retime fixed operational paths",
          ["common_csi.py","linear_csi.py","timing_csi.py"],[SETUP,BKU/"src/principle_bku.py"])
    old=json.loads((STUDY/"runs/csiLinearRep001/raw.json").read_bytes())
    with ProcessPoolExecutor(max_workers=8) as pool:
        summary=list(pool.map(job,old))
    dump(path/"raw.json",summary)
    print(len(summary))
