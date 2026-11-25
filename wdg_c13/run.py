"""Paired, equal-cost physical acquisition and memory interventions."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic,process_time

import numpy as np
from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation,rejected
from wdg_c4.runtime import ROOT,RUNTIME
from wdg_c7.run import launch,read
from wdg_c13.learner import POLICIES,CHANNELS,MEMORY
from wdg_c13.world import Episode,FAMILIES,PHYSICAL_STEPS,ROOTS,design

HERE=Path(__file__).resolve().parent
BINDS=("wdg_c13/worker.py","wdg_c13/learner.py")


def h(b):
    return sha256(b).hexdigest()


def freeze():
    files=(*BINDS,"wdg_c13/run.py","wdg_c13/world.py","wdg_c13/PREREGISTRATION_KO.md","wdg_c7/run.py",
           "wdg01a/common.py","wdg01a/registry.py","wdg_c2/run_successor.py","wdg01b/session.py",
           "wdg_multicore/isolation.py","wdg_multicore/contract.py","wdg_c4/runtime.py")
    return {"source":{f:h((ROOT/f).read_bytes()) for f in files},"roots":ROOTS,"runtime":{
        "python":h((RUNTIME/"portable/bin/python3.13").read_bytes()),"numpy":np.__version__,
        "numpy_bin":h(Path(np._core._multiarray_umath.__file__).read_bytes()),"bwrap":h(Path("/usr/bin/bwrap").read_bytes())}}


def save(path,v):
    raw=encode(v)
    with path.open("xb") as f:
        f.write(raw)
    return {"bytes":len(raw),"sha256":h(raw)}


def guard(call):
    v=call("boundary")
    check(v["ns"]!=os.readlink("/proc/self/ns/mnt"),"same evaluator namespace")
    return v|{"private_input_rejected":rejected(lambda:call("init",secret_ground_truth=42),"InformationLeakageError")}


def seal(ev,label,body,open_result):
    req=ev.lock({"revision":len(ev.trace)},{"event":label,"inputs":body})
    result=ev.release(req,open_result)
    ev.trace.append({"event":label,"observation_sha":digest(result)})
    return result


def execute(ev,spec,stream,inds,choices,predict,goal,label):
    env={k:[Episode(spec,stream,i) for i in inds] for k in choices}
    traces=seal(ev,label+"_routes",{"indices":inds,"routes":choices},lambda:{
        k:[{"route":a,"observations":e.trace_for(a)} for e,a in zip(v,choices[k],strict=True)] for k,v in env.items()})
    forecast=predict(traces)
    revealed=seal(ev,label+"_terminal",{"observed":traces,"forecast":forecast},lambda:{
        k:[e.finish(p["guess"],goal) for e,p in zip(v,forecast[k],strict=True)] for k,v in env.items()})
    check(all(e.clock==PHYSICAL_STEPS and e.done for items in env.values() for e in items),"differential physical cost")
    data={k:[r|s|{"guess":p["guess"]} for r,s,p in zip(v,revealed[k],forecast[k],strict=True)] for k,v in traces.items()}
    return data,forecast


def control(rows):
    return {k:[{"p":.5,"guess":1 if i%2 else -1} for i in range(len(v))] for k,v in rows.items()}


def arithmetic(data,forecast):
    scored={}
    for arm,records in data.items():
        vals=[]
        for obs,p in zip(records,forecast[arm],strict=True):
            y=(1+obs["guess"]*(1 if obs["win"] else -1))/2
            row={"route":obs["route"],"error":1-obs["win"],"brier":(p["p"]-y)**2,"p":p["p"]}
            if "ridge" in p:
                row["ridge_brier"]=(p["ridge"]-y)**2
            vals.append(row)
        scored[arm]=vals
    return scored


def omit_aux(rows):
    return [{k:v for k,v in r.items() if k!="aux"} for r in rows]


def study_b(ev,d,call,idx,out):
    warm,_=execute(ev,d,101,list(range(32)),{"warm":[i%4 for i in range(32)]},control,"current","B_warm")
    call("warmup",rows=warm["warm"])
    rng=np.random.default_rng([d.root,7451])
    coverage=rng.permutation(np.repeat(np.arange(4),6)).tolist()
    neutral=rng.permutation(np.repeat(np.arange(4),3)).tolist()
    acq=[]
    for start in range(0,24,4):
        inds=list(range(start,start+4))
        candidates=call("choose",indices=inds,schedule={"coverage":[coverage[i] for i in inds],
                                                       "half":[neutral[i//2] for i in inds]})
        arms={k:candidates[k] for k in POLICIES}
        r,p=execute(ev,d,202,inds,arms,lambda z:call("current",rows=z),"current",f"B_acquisition_{start}")
        learn=call("acquire",rows=r)
        acq.append({"selected":arms,"ranking":candidates["common_scores"],"scores":arithmetic(r,p),"learn":learn})
    if idx==0:
        boot=call("state")
        ck=save(out/"checkpoint.json",boot)
    src=call("representation")
    novel=idx%4
    restricted=[i for i in range(4) if i!=novel]
    future_hold=list(range(32))
    calibration,_=execute(ev,d,303,list(range(12)),{"cal":[restricted[i%3] for i in range(12)]},
                          control,"future","B_new_label")
    labels=omit_aux(calibration["cal"])
    trace=call("fit_receivers",rows=labels[:4],tag="four")
    restore=None
    if idx==0:
        with launch(BINDS,BINDS[0],state=out/"checkpoint.json") as (other,_):
            guard(other)
            wrong=rejected(lambda:other("restore",stamp="c"*64),"checkpoint hash mismatch")
            check(other("restore",stamp=ck["sha256"])==digest(boot),"state identity")
            check(other("representation")==src,"source weights, permutation or RNG")
            check(other("fit_receivers",rows=labels[:4],tag="four")==trace and other("state")==call("state"),
                  "next update or state")
            pred={k:[{j:r[j] for j in ("observations","route")} for r in labels[:4]] for k in CHANNELS}
            check(other("future",rows=pred,tag="four")==call("future",rows=pred,tag="four"),
                  "next forecast and action")
        restore={"checkpoint":ck,"damaged_hash_rejected":wrong,"same_rng_and_source_state":True,"same_next_update":True,
                 "same_prediction_and_action":True}
    batch={}
    for k,tag in ((4,"four"),(12,"twelve")):
        if k==12:
            call("fit_receivers",rows=labels,tag=tag)
        chosen={a:[i%4 for i in future_hold] for a in CHANNELS}
        r,p=execute(ev,d,404,future_hold,chosen,lambda z:call("future",rows=z,tag=tag),"future","B_hold_"+tag)
        batch[tag]=arithmetic(r,p)
        for x in ("coverage","coverage_shuffled"):
            check(all(a["observations"]==b["observations"] for a,b in zip(r["coverage"],r[x],strict=True)),
                  "nonpaired content probe")
    final=call("state")
    sh=final["source"]["shuffle"]
    raw=final["data"]["coverage"]
    check(all(raw[a]["route"]==raw[b]["route"] for a,b in sh["pairs"]),"shuffled across counts")
    return {"acquisition":acq,"future_holdout":batch,"withheld_future_calibration_route":novel,
            "source_representation_stamp":src,"shuffle":sh,"source_route_counts":{a:[sum(r["route"]==i for r in final["data"][a])
                  for i in range(4)] for a in POLICIES},"restoration":restore}


def study_a(ev,d,call):
    values={}
    for index,goal in enumerate(("current","future")):
        train,_=execute(ev,d,610+index,list(range(48)),{"fit":[i%4 for i in range(48)]},
                        control,goal,"A_fit_"+goal)
        receipt=call("fit_memory",goal=goal,rows=omit_aux(train["fit"]))
        idx=list(range(32))
        scores,pred=execute(ev,d,690+index,idx,{k:[i%4 for i in idx] for k in MEMORY},
                            lambda z:call("memory",goal=goal,rows=z),goal,"A_hold_"+goal)
        check(all(scores["selected"]==scores[s] and pred["selected"]==pred[s] for s in ("sham","restored")),
              "sham or restoration diverged")
        values[goal]={"memory":receipt,"holdout":arithmetic(scores,pred),
                      "changed_predictions":sum(a!=b for a,b in zip(pred["selected"],pred["replaced"],strict=True)),
                      "changed_actions":sum(a["guess"]!=b["guess"] for a,b in zip(pred["selected"],pred["replaced"],strict=True))}
    return values


def trial(root,i,path,stamp):
    d=design(root,i)
    ev=Evaluation("future_experience",stamp,asdict(d),path)
    ev.evaluator_sha=stamp
    t,c=monotonic(),process_time()
    with launch(BINDS,BINDS[0]) as (call,cost):
        boundary=guard(call)
        call("init",seed=int(digest(["c13",root])[:15],16))
        b=study_b(ev,d,call,i,path)
        a=study_a(ev,d,call)
        data=call("state")
        state=save(path/"state.json",data)
        times=call("cost")
    check(monotonic()-t<90 and cost["rss"]<=256*1024 and state["bytes"]<=1024**2,"resource ceiling")
    return {"root":root,"index":i,"family":d.family,"world":asdict(d),"status":"COMPLETED",
            "A":a,"B":b,"state":state,"boundary":boundary,"bad_receipt_rejected":ev.probes["bad_receipt_rejected"],
            "telemetry":cost|{"evaluator_cpu":process_time()-c,"operations_cpu":times,"wall_s":monotonic()-t},
            "journal":ev.registry.history()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--family",choices=FAMILIES)
    p.add_argument("--output",type=Path)
    p.add_argument("--recover-from",type=Path)
    a=p.parse_args()
    code=freeze()
    if a.freeze:
        print(encode(code).decode())
        return
    check(code==read(HERE/"frozen.json"),"frozen code mismatch")
    a.output.mkdir(parents=True,exist_ok=False)
    for i,r in enumerate(code["roots"]):
        if design(r,i).family!=a.family:
            continue
        if a.recover_from:
            old=a.recover_from/str(r)/"result.json"
            if old.is_file() and read(old)["status"]=="COMPLETED":
                continue
        path=a.output/str(r)
        path.mkdir()
        try:
            result=trial(r,i,path,digest(code))
        except Exception as e:
            result={"root":r,"index":i,"status":"TECHNICAL_FAILURE","error":type(e).__name__+": "+str(e)}
        save(path/"result.json",result)
        print(r,result["status"],result.get("error",""),flush=True)


if __name__=="__main__":
    main()
