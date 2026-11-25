"""Preregistered temporal-world experiment. Save raw records after each root."""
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
from wdg_c11.learner import ARMS
from wdg_c11.world import ACTIONS,ROOTS,Plant,design,samples

HERE=Path(__file__).resolve().parent
BINDS=("wdg_c11/worker.py","wdg_c11/learner.py")


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze():
    files=(*BINDS,"wdg_c11/run.py","wdg_c11/world.py","wdg_c11/PREREGISTRATION_KO.md","wdg_c7/run.py",
           "wdg01a/common.py","wdg01a/registry.py","wdg_c2/run_successor.py","wdg01b/session.py",
           "wdg_multicore/isolation.py","wdg_multicore/contract.py","wdg_c4/runtime.py")
    return {"files":{x:hash_file(ROOT/x) for x in files},"roots":ROOTS,
            "runtime":{"python":hash_file(RUNTIME/"portable/bin/python3.13"),"numpy":np.__version__,
                       "numpy_binary":hash_file(Path(np._core._multiarray_umath.__file__)),
                       "bwrap":hash_file(Path("/usr/bin/bwrap"))}}


def save(path,state):
    raw=encode(state)
    with path.open("xb") as f:
        f.write(raw)
    return {"bytes":len(raw),"sha256":sha256(raw).hexdigest()}


def guard(call):
    state=call("boundary")
    check(state["ns"]!=os.readlink("/proc/self/ns/mnt"),"learner role namespace")
    return state|{"secrets_rejected":rejected(lambda:call("init",secret_world=42),"InformationLeakageError")}


def seal(ev,phase,view,description,values):
    request=ev.lock({"revision":phase},{"operation":view,"input":description})
    return ev.release(request,values)


def action(p,target):
    return min(range(len(ACTIONS)),key=lambda i:((p[i]-target)**2+.016*ACTIONS[i]**2,i))


def rollout(spec,call,ev,stage,trial):
    arms={name:Plant(spec,stage,6201+trial) for name in ARMS}
    values={name:{"cost":0.,"regret":0.,"mse":0.} for name in arms}
    horizon=14
    distinct=[]
    for time in range(horizon):
        public={name:[p.observation()+[a] for a in ACTIONS] for name,p in arms.items()}
        target=arms["bank"].targets[arms["bank"].t]
        preds=call("predict",phase=stage,inputs=public)
        choice={name:action(preds[name],target) for name in arms}
        if time==0:
            check(len({digest(v) for v in public.values()})==1,"unequal initial histories")
            check(preds["restored"]==preds["bank"],"restore did not match on common input")
            distinct.append(preds["content_replaced"]!=preds["bank"])
        def reveal():
            out={}
            for name,p in arms.items():
                costs=p.costs()
                selected=choice[name]
                y=p.take(ACTIONS[selected])
                c=(y-target)**2+.016*ACTIONS[selected]**2
                check(abs(costs[selected]-c)<1e-12,"action outcome inconsistency")
                out[name]={"y":y,"cost":c,"local_oracle_cost":min(costs)}
            return out
        fixed={"trial":trial,"time":time,"goal":target,"observations":public,
               "predictions":preds,"actions":{k:ACTIONS[i] for k,i in choice.items()}}
        seen=seal(ev,stage+1,"sealed_closed_loop_step",fixed,reveal)
        for name,v in seen.items():
            values[name]["cost"]+=v["cost"]/horizon
            values[name]["regret"]+=(v["cost"]-v["local_oracle_cost"])/horizon
            values[name]["mse"]+=(preds[name][choice[name]]-v["y"])**2/horizon
        check(preds["bank"]==preds["restored"] and choice["bank"]==choice["restored"]
              and seen["bank"]==seen["restored"],"restored rollout diverged")
    return {"metrics":values,"common_input_non_equivalent":any(distinct),"horizon":horizon,
            "actions":horizon*len(arms)}


def witness(spec):
    a,b=(Plant(spec,2,80001) for _ in range(2))
    for _ in range(8):
        a.take(-1)
        b.take(1)
    x,y=a.observation(),b.observation()
    check(x[-2:]==y[-2:] and x!=y,"history witness")
    return {"identical_current_sensors":x[-2:],"same_action":0,
            "histories":[x,y],"outcome_gap":abs(a.outcomes(0)[0]-b.outcomes(0)[0])}


def trial(root,index,out,sig):
    spec=design(root,index)
    ev=Evaluation("edison",sig,asdict(spec),out)
    ev.evaluator_sha=sig
    clock,cput=monotonic(),process_time()
    rows=[]
    checkpoint=None
    restore=None
    retention=None
    probe=[]
    learn_seed=int(digest(["c11",root])[:15],16)
    with launch(BINDS,BINDS[0]) as (call,cost):
        isolation=guard(call)
        call("init",seed=learn_seed)
        for stage in range(4):
            budget=(96,40) if stage<2 else (32,24)
            pairs={k:samples(spec,stage,i,n) for k,i,n in zip(("fit","validation"),(1101,1102),budget,strict=True)}
            revealed=seal(ev,stage,"funded_common_observations",{
                k:[x for x,_ in v] for k,v in pairs.items()},lambda:pairs)
            began=process_time()
            trace=call("fit",**revealed)
            core_fit_reviewer_cpu=process_time()-began
            choices=[x for x,_ in pairs["validation"][:9]]
            if stage<2:
                probe.append(choices)
            if stage==2 and index==0:
                state=call("state")
                checkpoint=save(out/"C_checkpoint.json",state)
                original=digest(state)
            when=[rollout(spec,call,ev,stage,i) for i in range(2)] if stage>=2 else []
            rows.append({"stage":stage,"trace":trace,"closed_loop":when,"fit_rows":sum(budget),
                         "evaluator_wait_cpu":core_fit_reviewer_cpu})
            if stage==2:
                before_old=[call("predict",phase=i,inputs={"bank":v}) for i,v in enumerate(probe)]
            if stage==3:
                after_old=[call("predict",phase=i,inputs={"bank":v}) for i,v in enumerate(probe)]
                retention={"identical":before_old==after_old,"cases":sum(len(v) for v in probe),
                           "before":before_old,"after":after_old}
                check(retention["identical"],"unrelated state changed")
                if checkpoint is not None:
                    with launch(BINDS,BINDS[0],state=out/"C_checkpoint.json") as (clone,extra):
                        guard(clone)
                        corrupt=rejected(lambda:clone("restore",stamp="f"*64),"checkpoint hash mismatch")
                        check(clone("restore",stamp=checkpoint["sha256"])==original,"state identity")
                        clone_trace=clone("fit",**revealed)
                        check(clone_trace==trace and clone("state")==call("state"),"state/next update diverged")
                        p=call("predict",phase=3,inputs={arm:choices for arm in ARMS})
                        q=clone("predict",phase=3,inputs={arm:choices for arm in ARMS})
                        check(p==q and [action(v[:3],0.) for v in p.values()]==[action(v[:3],0.) for v in q.values()],
                              "post-update inference/actions")
                    restore={"checkpoint":checkpoint,"bad_hash_rejected":corrupt,"same_next_state_rng":True,
                             "same_update_and_candidate_order":True,"predictions_actions_equal":True}
        model=call("state")
    storage=save(out/"state.json",model)
    elapsed=monotonic()-clock
    check(elapsed<60 and storage["bytes"]<1024**2 and cost["rss"]<256*1024,"development budget exceeded")
    return {"root":root,"index":index,"status":"COMPLETED","world":asdict(spec),"edges":rows,
            "counterfactual_history_witness":witness(spec),"restore":restore,
            "retention":retention,"state":storage,"boundary":isolation,
            "bad_receipt_rejected":ev.probes["bad_receipt_rejected"],"journal":ev.registry.history(),
            "cost":cost|{"wall_seconds":elapsed,"evaluator_cpu":process_time()-cput}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--output",type=Path)
    p.add_argument("--recover-from",type=Path)
    p.add_argument("--family",choices=("delay","hysteresis"))
    a=p.parse_args()
    f=freeze()
    if a.freeze:
        print(encode(f).decode())
        return
    check(f==read(HERE/"frozen.json"),"frozen code mismatch")
    a.output.mkdir(parents=True,exist_ok=False)
    for idx,root in enumerate(f["roots"]):
        if a.family and design(root,idx).family!=a.family:
            continue
        if a.recover_from:
            prior=a.recover_from/str(root)/"result.json"
            if prior.exists() and read(prior)["status"]=="COMPLETED":
                continue
        out=a.output/str(root)
        out.mkdir()
        try:
            row=trial(root,idx,out,digest(f))
        except Exception as exc:
            row={"root":root,"index":idx,"status":"TECHNICAL_FAILURE","error":type(exc).__name__+": "+str(exc)}
        save(out/"result.json",row)
        print(root,row["status"],row.get("error",""),flush=True)


if __name__=="__main__":
    main()
