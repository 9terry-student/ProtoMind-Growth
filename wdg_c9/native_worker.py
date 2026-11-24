"""Numeric-only native component adapter. Source code is mounted read-only by pin."""
from base64 import b64encode
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import resource
import sys
from time import process_time

sys.path[:0]=["/repo","/payload","/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check, digest, encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()

track=None
state=None


def h_api():
    import numpy as np
    os.environ.setdefault('USER','wdg')
    os.environ.setdefault('LOGNAME','wdg')
    import torch
    from p18_adaptive_core_h012.core import Core, inputs
    return np,torch,Core,inputs


def h_select(core, menu, version):
    np,torch,_,inputs=h_api()
    namespace={"np":np,"torch":torch,"inputs":inputs}
    exec(compile(Path("/payload/native_select.py").read_bytes(),"native_select.py","exec"),namespace)
    former=core.block
    if version=="blocked":
        core.block=slice(None)
    used=set()
    forecasts=[]
    for _ in range(12):
        index, trace=namespace["select"](core,menu,used,"random" if version=="random" else "full")
        used.add(index)
        forecasts.append([index,trace])
    core.block=former
    return forecasts


def t_api():
    from inquiry_017.policy import fit_source_concept_from_obs, table_grid_vecs, fitted, raw_masks, predict
    from inquiry_017.store import KnowledgeStore
    return fit_source_concept_from_obs,table_grid_vecs,fitted,raw_masks,predict,KnowledgeStore


def run(op,r):
    global track,state
    if op=="boundary":
        check(sys.flags.isolated and not Path("/mnt/c").exists() and not Path("/vault").exists()
              and not Path("/repo/wdg_c9/native.py").exists() and not Path("/payload/key").exists()
              and len(Path("/proc/net/route").read_text().splitlines())==1,"boundary")
        return {"mount":os.readlink("/proc/self/ns/mnt"),"no_network":True,"no_evaluator_files":True}
    if op=="init":
        track=r["track"]
        if track=="h012":
            _,torch,Core,_=h_api()
            c=Core(r["seed"])
            c.train(r["warm"],48)
            c.calibrate(r["cal"])
            for subset in (r["warm"][::2],r["warm"][1::2]):
                m=Core(r["seed"]+len(c.fit_members)+1)
                m.train(subset,32)
                c.fit_members.append(m.net)
            state={"origin":c,"core_rng":torch.get_rng_state().tolist(),"models":{}}
            return c.snapshot()["sha256"]
        fit,*_,KS=t_api()
        store=KS()
        receipt=[]
        for action,(train,val) in enumerate(r["sources"]):
            ok,vec,margin=fit(train,val,{"source_log_margin":2.995732273553991,"source_effect":0.3})
            cid=store.register_concept(vec,"source",1,action)[0] if ok else None
            receipt.append({"approved":ok,"cid":cid,"margin":margin})
        state={"store":store,"ids":[x["cid"] for x in receipt],"phases":[]}
        return receipt
    if op=="restore":
        raw=Path("/state/input.json").read_bytes()
        check(sha256(raw).hexdigest()==r["sha256"],"corrupt state")
        track,state=pickle.loads(raw)
        if track=="h012":
            _,torch,_,_=h_api()
            torch.set_rng_state(torch.tensor(state["core_rng"],dtype=torch.uint8))
        return summary()
    if op=="export":
        raw=pickle.dumps((track,state),protocol=5)
        return {"bytes":b64encode(raw).decode(),"sha256":sha256(raw).hexdigest(),"semantic":summary()}
    if op=="h_probe":
        c=state["origin"]
        snapshot=c.snapshot()["sha256"]
        out={arm:h_select(c.fork(),r["menu"],arm) for arm in ("full","blocked","random")}
        check(c.snapshot()["sha256"]==snapshot,"inference mutated origin")
        return out
    if op=="h_revise":
        c=state["origin"].fork()
        result=c.revise(r["selected"],"cow",steps=26)
        state["models"][r["arm"]]=c
        return result
    if op=="h_predict":
        models={"origin":state["origin"],**state["models"]}
        return {key:[x.tolist() for x in c.predict(r["rows"])] for key,c in models.items()}
    if op=="t_fit":
        _,gridfit,fitted,masks,predict,_=t_api()
        obs=r["rows"]
        ids=state["ids"]
        vectors=[state["store"].concept_vector(cid) if cid is not None else [0]*64 for cid in ids]
        one,two=vectors
        tables={k:gridfit(obs,v)[0] for k,v in {
            "composition":vectors,"first":[one],"second":[two],
            "content_substitution":[one,[two[i^21] for i in range(64)]],
        }.items()}
        tables["singles"]=[(p+q)/2 for p,q in zip(tables["first"],tables["second"],strict=True)]
        model=fitted(obs,masks(3),{})[0]
        tables["raw"]=[predict(model,{},i) for i in range(64)]
        state["phases"].append({"rows":obs,"forecasts":tables,"phase":r["phase"]})
        return tables
    if op=="t_last":
        return state["phases"][-1]["forecasts"]
    raise ValueError(op)


def summary():
    if track=="h012":
        return {n:c.snapshot()["sha256"] for n,c in {"origin":state["origin"],**state["models"]}.items()} | {"core_rng":digest(state["core_rng"])}
    return digest({"store":state["store"].to_dict(),"ids":state["ids"],"phases":state["phases"]})


for line in sys.stdin.buffer:
    try:
        r=json.loads(line)
        op=r.pop("op")
        audit_core_ingress(r)
        out={"value":run(op,r),"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as exc:
        out={"error":type(exc).__name__+": "+str(exc)}
    sys.stdout.buffer.write(encode(out)+b"\n")
