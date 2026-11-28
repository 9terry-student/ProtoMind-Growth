"""Source-matched transfer with actual per-task stopping and cumulative accounting."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import time

from common_csi import dump, roots, run_path, seed
import numpy as np
from principle_bku import core_proposal, data, ridge

D=8
CHECKS=(4,8,16,24,32)
ARMS=("Direct","BKU_SVD","Random","PooledReplay","CovEB","MultiTask")


def cold_cov(fits,floor):
    x=np.stack(fits)
    mean=x.mean(0)
    centered=x-mean
    cov=centered.T@centered/(len(x)-1)
    return mean,np.linalg.inv(cov+floor*np.eye(D))


def solve(x,y,mean,precision):
    return np.linalg.solve(x.T@x+precision,x.T@y+precision@mean)


def mtl(raw,r,n=7):
    fit=[ridge(x,y) for x,y in raw]
    b=np.linalg.svd(fit,full_matrices=False)[2][:r].T
    for _ in range(n):
        f=[ridge(x@b,y) for x,y in raw]
        xx=np.concatenate([np.einsum("ni,j->nij",x,z).reshape(len(x),-1) for (x,y),z in zip(raw,f)])
        yy=np.concatenate([y for x,y in raw])
        b=np.linalg.qr(ridge(xx,yy,.20).reshape(D,r))[0][:,:r]
    return b


def fit_sources(source,root):
    train=[(a[:24],b[:24]) for a,b in source]
    valid=[(a[24:],b[24:]) for a,b in source]
    fs=[ridge(x,y) for x,y in train]
    rng=np.random.default_rng(seed("csi-source-basis",root))
    models={"Direct":("direct",None,None)}
    cost={"Direct":0.}
    tick=time.process_time()
    b,r,_,_=core_proposal(fs,valid,rng)
    # Keep original BKU policy as a reference; the stronger arms have exactly the same 480 observations.
    cost["BKU_SVD"]=time.process_time()-tick
    models["BKU_SVD"]=("hard",b,None)
    rnd=np.linalg.qr(rng.normal(size=(D,D)))[0][:,:r]
    models["Random"]=("hard",rnd,None)
    cost["Random"]=cost["BKU_SVD"]
    tick=time.process_time()
    pool=ridge(np.concatenate([x for x,y in source]),np.concatenate([y for x,y in source]))
    models["PooledReplay"]=("prior",pool,np.eye(D)*.15)
    cost["PooledReplay"]=time.process_time()-tick
    tick=time.process_time()
    candidates=[]
    for floor in (.004,.018,.08,.24):
        mu,prec=cold_cov(fs[:7],floor)
        err=[]
        for j in range(7,10):
            x,y=source[j]
            beta=solve(x[:8],y[:8],mu,.015*prec)
            err.append(float(np.square(x[24:]@beta-y[24:]).mean()))
        candidates.append((float(np.mean(err)),floor))
    floor=min(candidates)[1]
    mu,prec=cold_cov([ridge(x,y) for x,y in source],floor)
    models["CovEB"]=("prior",mu,.015*prec)
    cost["CovEB"]=time.process_time()-tick
    tick=time.process_time()
    scores=[]
    for k in (1,2,4,6):
        basis=mtl(train[:7],k)
        vals=[]
        for j in range(7,10):
            x,y=source[j]
            beta=ridge(x[:8]@basis,y[:8])
            vals.append(float(np.square(x[24:]@basis@beta-y[24:]).mean()))
        scores.append((float(np.mean(vals)),k))
    winner=min(scores)[1]
    models["MultiTask"]=("hard",mtl(source,winner),None)
    cost["MultiTask"]=time.process_time()-tick
    # Time source local coefficient fits used by the BKU and empirical covariance search.
    tick=time.process_time()
    for x,y in train:
        ridge(x,y)
    spent=time.process_time()-tick
    for a in ("BKU_SVD","Random","CovEB"):
        cost[a]+=spent
    return models,cost,{"BKU_rank":r,"mtl_rank":winner,"cov_floor":floor}


def adapt(model,x,y):
    k,b,p=model
    if k=="hard":
        return b@ridge(x@b,y)
    if k=="direct":
        return ridge(x,y)
    return solve(x,y,b,p)


def task(model,x,y,validation,evaluation):
    cost=0.
    count=0
    previous=False
    result={}
    found=False
    for i,k in enumerate(CHECKS):
        start=time.process_time()
        beta=adapt(model,x[:k],y[:k])
        v,z=validation[i]
        risk=float(np.square(v@beta-z).mean())
        cost+=time.process_time()-start
        count=k+8*(i+1)
        passed=risk<=.035
        if passed and previous:
            found=True
            break
        previous=passed
    u,w=evaluation
    operational_mse=float(np.square(u@beta-w).mean())
    # Fixed-shot diagnostics are held separate from the observed adaptive bill.
    for b in (4,8,16):
        v=adapt(model,x[:b],y[:b])
        result[b]=float(np.square(u@v-w).mean())
    return {"observations":count,"training":k,"audit_validation":count-k,"process_cpu":cost,
            "censored":not found,"intervention_stop_mse":operational_mse,"fixed":result}


def job(root,shared):
    rng=np.random.default_rng(seed("csi-linear-world",root,shared))
    u=np.linalg.qr(rng.normal(size=(D,D)))[0]
    rank=2 if shared else D
    def latent():
        return u[:,:rank]@rng.normal(0,1/np.sqrt(rank),rank)
    tick=time.process_time()
    source=[data(rng,latent(),48) for _ in range(10)]
    acquisition=time.process_time()-tick
    models,cost,meta=fit_sources(source,root)
    rows={name:[] for name in ARMS}
    for i in range(48):
        coef=latent()
        x,y=data(rng,coef,32)
        v=[data(rng,coef,8) for _ in CHECKS]
        q=data(rng,coef,128,True)
        for name,model in models.items():
            rows[name].append(task(model,x,y,v,q))
    profile={}
    for a,m in models.items():
        saved=sum(m_.nbytes for m_ in m[1:] if m_ is not None)
        profile[a]={"source_observations":0 if a=="Direct" else 480,
                    "source_cpu":cost[a]+(0 if a=="Direct" else acquisition),"retained_bytes":saved,
                    "tasks":rows[a]}
    return {"root":root,"shared":shared,"selection":meta,"arms":profile}


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("calibration","replication"));p.add_argument("id")
    arg=p.parse_args()
    from common_csi import BKU
    out=run_path(arg.id,arg.stage,["common_csi.py","linear_csi.py"],[BKU/"src/principle_bku.py"])
    jobs=list(product(roots(arg.stage),(False,True)))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(job,*zip(*jobs),chunksize=1))
    dump(out/"raw.json",rows)
    print(arg.id,len(rows))
