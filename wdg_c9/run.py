
"""Preregistered seven-stage F4 development protocol with sealed outcomes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic,process_time

import numpy as np
from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation,rejected
from wdg_c4.runtime import ROOT,RUNTIME
from wdg_c7.run import launch,read
from wdg_c9.world import World,SCHEDULE

HERE=Path(__file__).resolve().parent


def worker(state=None):
    return launch(("wdg_c9/worker.py","wdg_c9/model.py"),"wdg_c9/worker.py",state)


def stamp():
    files=[(HERE/f).relative_to(ROOT).as_posix() for f in ("run.py","worker.py","model.py","world.py","design.json",
        "PREREGISTRATION_KO.md")]
    files+=["wdg_c7/run.py","wdg01a/common.py","wdg01b/session.py","wdg_c2/run_successor.py","wdg_c4/runtime.py",
            "wdg_multicore/contract.py","wdg_multicore/isolation.py"]
    h=lambda p:sha256(p.read_bytes()).hexdigest()
    return {"files":{p:h(ROOT/p) for p in files},
            "runtime":{"numpy":np.__version__,"numpy_core":h(Path(np._core._multiarray_umath.__file__)),
                       "python":h(RUNTIME/"portable/bin/python3.13"),"bwrap":h(Path("/usr/bin/bwrap"))}}


def boundary(call):
    b=call("boundary")
    check(b["mount"]!=os.readlink("/proc/self/ns/mnt"),"shared role mounts")
    check(rejected(lambda:call("predict",obs=[{"secret_law":1}]),"InformationLeakageError"),"accepted forbidden value")
    return {**b,"forbidden_key_rejected":True}


def pair(ev,s,rows,label,pred):
    x=[r["x"] for r in rows]
    q=ev.lock(s,{"label":label,"observations":x,"predictions":pred,"physical_actions_per_observation":2})
    y=ev.release(q,lambda:[r["paired"] for r in rows])
    return x,y


def use(ev,s,rows,call,phase):
    obs=[r["x"] for r in rows]
    p=call("predict",obs=obs)
    actions={k:np.asarray(v).argmax(axis=1).tolist() for k,v in p.items()}
    r=ev.release(ev.lock(s,{"phase":phase,"observations":obs,"predictions":p,"actions":actions}),
           lambda:{"expected":[r["mean"] for r in rows],"latent_law":[r["law"] for r in rows],
                   "executed_rewards":{k:[r["paired"][a] for r,a in zip(rows,v,strict=True)] for k,v in actions.items()}})
    y=np.asarray(r["expected"])
    out={}
    for k,v in p.items():
        ans=np.asarray(v)
        regret=y.max(axis=1)-y[np.arange(len(y)),actions[k]]
        out[k]={"regret":float(regret.mean()),"mse":float(np.mean((ans-y)**2)),
                "optimal_actions":int((regret<1e-10).sum()),"real_payoff":float(np.mean(r["executed_rewards"][k]))}
    return out,p,obs


def preserve(file,value):
    raw=encode(value)
    with file.open("xb") as f:
        f.write(raw)
    return {"bytes":len(raw),"sha256":sha256(raw).hexdigest()}


def run_case(spec,cfg,output,code):
    start,cpu=monotonic(),process_time()
    ev=Evaluation("edison",code,spec,output)
    ev.evaluator_sha=code
    w=World(spec["root"],spec["kind"],spec["family"])
    stages=[]
    receipt=None
    with worker() as (call,cost):
        b=boundary(call)
        obs,y=pair(ev,{"revision":0},w.sample(0,96),"anchor_fit",{"cold_prior":True})
        origin=call("initialize",seed=spec["root"]+911,rows=list(map(list,zip(obs,y,strict=True))))
        for phase in range(1,len(SCHEDULE)):
            original=call("state")
            x,y=pair(ev,original,w.sample(phase,16),f"fit{phase}",{"candidate_fit_only":True})
            proposal=call("start",rows=list(map(list,zip(x,y,strict=True))))
            q=w.sample(phase,8)
            qx=[r["x"] for r in q]
            x,y=pair(ev,call("state"),q,f"select{phase}",call("before_selection",obs=qx))
            decision=call("choose",obs=x,ys=y)
            active=call("state")
            score,pred,held=use(ev,active,w.sample(phase,48),call,phase)
            feedback=w.sample(phase,12)
            fx=[r["x"] for r in feedback]
            x,y=pair(ev,active,feedback,f"utility_feedback{phase}",call("before_selection",obs=fx))
            update=call("feedback",obs=x,ys=y)
            actual=call("state")
            entry={"phase":phase,"archive":proposal,"decision":decision,"score":score,
                   "after_feedback":update,"history_rows":actual["revision"]}
            if phase==4 and spec["root"]==cfg["restore_root"]:
                checkpoint=preserve(output/"phase4_before_feedback.json",active)
                with worker(output/"phase4_before_feedback.json") as (new,_):
                    boundary(new)
                    bad=rejected(lambda:new("restore",sha256="0"*64),"snapshot checksum mismatch")
                    new("restore",sha256=checkpoint["sha256"])
                    check(new("state")==active and new("predict",obs=held)==pred and
                          new("feedback",obs=x,ys=y)==update and new("state")==actual,"continuation replay changed")
                    receipt={"checkpoint":checkpoint,"full_state_exact":True,"bad_hash_rejected":bad,
                             "same_action_and_forecast":True,"next_update_exact":True,"phase":phase}
            stages.append(entry)
        final=call("state")
        state=preserve(output/"state.json",final)
        tracked=call("cost")
    wall=monotonic()-start
    check(wall<=cfg["wall_per_root"] and cost["rss"]<=cfg["max_rss_kib"] and
          len(final["history"])==312 and state["bytes"]<=cfg["state_bytes_ceiling"],"resource limits")
    return {**spec,"origin":origin,"status":"COMPLETED","state":state,"stages":stages,"restore":receipt,
            "boundary":b,"cost":{**cost,"evaluator_cpu":process_time()-cpu,"wall":wall,"components":tracked},
            "journal":ev.registry.history()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    f=stamp()
    if args.freeze:
        print(json.dumps(f,indent=2))
        return
    check(f==read(HERE/"frozen.json"),"frozen execution drift")
    cfg=read(HERE/"design.json")
    args.output.mkdir(parents=True,exist_ok=False)
    for spec in cfg["roots"]:
        out=args.output/str(spec["root"])
        out.mkdir()
        try:
            row=run_case(spec,cfg,out,digest(f))
        except Exception as exc:
            row={**spec,"status":"TECHNICAL_FAILURE","reason":type(exc).__name__+": "+str(exc)}
        (out/"result.json").write_bytes(encode(row)+b"\n")
        print(spec["root"],row["status"],row.get("reason",""),flush=True)


if __name__=="__main__":
    main()
