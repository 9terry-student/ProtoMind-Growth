"""Matched fresh child utility, harmful-state interventions and expired-expression tests."""
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from common_bku import LUK, STUDY, check, dump, provenance, roots, SPEC
import numpy as np

from core_bku import Snapshot, WindowBus
from nn_np import Adam, Child, F32, gain, predict, scores, seed, train, weights_hash
from world_luk import READ, STEPS, counterfactual, make

DIR=STUDY/"runs/utility001"
TARGETS=("source","related2","changed")
ARMS=("Real","Blocked","Restored","Random","Permuted","Standardized","Residualized","Unrelated","WarmExposure")


def raw_history(item):
    local=np.concatenate((item[0][:,:-1],item[1]),axis=-1)
    n,t,d=local.shape
    p=np.concatenate((np.zeros((n,31,d),dtype=F32),local),axis=1)
    ix=np.arange(t)[:,None]+np.arange(32)[None,:]
    return np.concatenate((p[:,ix,:].reshape(n,t,-1),np.ones((n,t,1),F32)),axis=-1)


def transform(source,item):
    x=raw_history(item)
    b=source.call(item)
    xt=x.reshape(-1,x.shape[-1]).astype(np.float64)
    y=b.reshape(-1,b.shape[-1]).astype(np.float64)
    coef=np.linalg.solve(xt.T@xt+np.eye(xt.shape[1])*1.0,xt.T@y)
    return coef.astype(F32),b.mean((0,1),keepdims=True),np.maximum(b.std((0,1),keepdims=True),.03)


def source_bank(family,root,phase,sid):
    model=Child("state",seed("bku-source",root))
    opt=Adam(model,.008)
    tr=[make(family,root,"train",i,8,phase=phase,sid=sid) for i in range(16)]
    start=time.process_time()
    for it in tr:
        train(model,opt,it,F32(0),None,3)
    return Snapshot(model,None,{},Child("state",0),0,15),tr,time.process_time()-start


def assay(family,root,phase,source,unrelated=None,source_data=(),arms=ARMS,kind="window", anchor=None, stream=3301):
    tick=time.process_time()
    st=[make(family,root,"train",i,8,phase=phase,sid=stream) for i in range(8)]
    test=make(family,root,"heldout",8,48,phase=phase,sid=stream+32)
    lo,hi,actual=counterfactual(family,root,8,phase=phase,sid=stream+48)
    projection=transform(source,st[0]) if set(arms)&{"Standardized","Residualized"} else None
    cached={}
    call_cost={}
    random=source.model.fresh()

    def bus(mode,item,k):
        if mode in ("Blocked","WarmExposure"):
            return None
        ref=(mode,k)
        if ref not in cached:
            start=time.process_time()
            if mode=="Random":
                val=random.forward(item)[1]
            elif mode=="Unrelated":
                val=unrelated.call(item)
            else:
                val=source.call(item)
                if mode=="Permuted":
                    perm=np.roll(np.arange(val.shape[0]),1+seed("bku-permutation",root,k)%(val.shape[0]-1))
                    val=val[perm]
                elif mode=="Standardized":
                    val=((val-projection[1])/projection[2])*.25
                elif mode=="Residualized":
                    val=val-raw_history(item)@projection[0]
            cached[ref]=val
            call_cost[ref]=time.process_time()-start
        return cached[ref]

    init=seed("bku-fresh-child",root,stream)
    base=lambda it:F32(0) if anchor is None else predict(anchor,it)
    models={arm:WindowBus(init) if kind=="window" else Child("state",init) for arm in arms}
    opts={a:Adam(m,.008) for a,m in models.items()}
    assert len({id(o.model) for o in opts.values()})==len(arms)
    assert len({weights_hash(m) for m in models.values()})==1
    starting=weights_hash(source.model)
    out={}
    for arm in arms:
        m,opt=models[arm],opts[arm]
        if arm=="WarmExposure":
            for x in source_data:
                train(m,opt,x,F32(0),None,3)
        curve=[]
        fit_cpu=0.
        parent_cpu=0.
        recent=None
        for b in range(9):
            mode="Blocked" if arm=="Restored" and b<3 else "Real" if arm=="Restored" else arm
            bg=base(test)
            row={"block":b,"native":scores(bg+predict(m,test,bus(mode,test,-1)),test[0]),
                 "common_real":scores(bg+predict(m,test,bus("Real",test,-1)),test[0]),
                 "common_blocked":scores(bg+predict(m,test),test[0])}
            curve.append(row)
            if b==3:
                recent=weights_hash(m)
            if b<8:
                x=st[b]
                feature=bus(mode,x,b)
                parent_cpu+=call_cost.get((mode,b),0)
                start=time.process_time()
                train(m,opt,x,base(x),feature,3)
                fit_cpu+=time.process_time()-start
        mode="Real" if arm=="Restored" else arm
        pred_hi=base(hi)+predict(m,hi,bus(mode,hi,-3))
        pred_lo=base(lo)+predict(m,lo,bus(mode,lo,-2))
        effect=float(np.square((pred_hi-pred_lo)[:,READ[0]]-actual).mean())
        out[arm]={"curve":curve,"fit_cpu":fit_cpu,"feature_call_cpu":parent_cpu,"parameters":m.nparams(),
                  "pre_restore_weights":recent,"heldout_effect_mse":effect}
    if "Restored" in out and out["Restored"]["pre_restore_weights"]!=out["Blocked"]["pre_restore_weights"]:
        raise AssertionError("Restoration altered the pre-switch learning history")
    assert weights_hash(source.model)==starting
    return {"arms":out,"training_transitions":8*8*STEPS,"assay_cpu":time.process_time()-tick}


def job(family,root):
    check("replication",root,family)
    real,train_data,cpu=source_bank(family,root,"source",3211)
    unrelated,_,cost=source_bank(family,root,"unrelated",3229)
    result={"family":family,"root":root,"source_transitions":16*8*STEPS,"source_cpu":cpu,
            "unrelated_cpu":cost,"source_state_hash":weights_hash(real.model),"assays":{}}
    for context in TARGETS:
        result["assays"][context]={}
        for kind in ("state","window"):
            result["assays"][context][kind]=assay(family,root,context,real,unrelated,train_data,kind=kind)
    dest=DIR/f"{family}__{root}.json"
    dump(dest,result)
    return family,root


if __name__=="__main__":
    if DIR.exists():
        raise FileExistsError(DIR)
    DIR.mkdir(parents=True)
    paths=[STUDY/"src"/p for p in ("common_bku.py","core_bku.py","evidence_bku.py","utility_bku.py")]
    paths.extend(LUK/"src"/p for p in ("nn_np.py","core_luk.py","world_luk.py","policies_luk.py","oracle_luk.py","cost_luk.py"))
    dump(DIR/"provenance.json",provenance("utility001","replication",paths))
    tasks=list(product(SPEC["families"],roots("replication")))
    with ProcessPoolExecutor(max_workers=6) as pool:
        for item in pool.map(job,*zip(*tasks),chunksize=1):
            print(*item,flush=True)
    dump(DIR/"completion.json",{"jobs":len(tasks),"errors":[]})
