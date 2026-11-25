"""Frozen independent panels with separate learner processes and sealed reveal."""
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
from wdg_c10.world import STRUCTURE_ROOTS,POLICY_ROOTS,structural,policies

HERE=Path(__file__).resolve().parent
WORKER="wdg_c10/worker.py"
MOUNTS=(WORKER,"wdg_c10/graph.py","wdg_c10/policy.py","wdg_c9/model.py")


def h(path):
    return sha256(path.read_bytes()).hexdigest()


def stamp():
    files=("wdg_c10/run.py","wdg_c10/world.py","wdg_c10/PREREGISTRATION_KO.md","wdg_c9/world.py","wdg_c7/run.py",
           "wdg01a/common.py","wdg01a/registry.py","wdg01b/session.py","wdg_c2/run_successor.py","wdg_c4/runtime.py",
           "wdg_multicore/contract.py","wdg_multicore/isolation.py",*MOUNTS)
    return {"files":{p:h(ROOT/p) for p in files},
            "runtime":{"numpy":np.__version__,"numpy_binary":h(Path(np._core._multiarray_umath.__file__)),
                       "python":h(RUNTIME/"portable/bin/python3.13"),"bwrap":h(Path("/usr/bin/bwrap"))},
            "roots":{"structure":STRUCTURE_ROOTS,"policy":POLICY_ROOTS}}


def guard(call):
    b=call("boundary")
    check(b["namespace"]!=os.readlink("/proc/self/ns/mnt"),"same role namespace")
    b["secrets_blocked"]=rejected(lambda:call("init",secret_outcome=42),"InformationLeakageError")
    return b


def seal(ev,rev,label,observed,projections,private):
    req=ev.lock({"revision":rev},{"label":label,"observations":observed,"projections":projections})
    return ev.release(req,private)


def state_file(path,state):
    blob=encode(state)
    with path.open("xb") as f:
        f.write(blob)
    return {"bytes":len(blob),"sha256":sha256(blob).hexdigest()}


def graph_trial(ev,call,root,index,out):
    kind,phases=structural(root,index)
    seed=int(digest(["structure",root])[:15],16)
    call("init",seed=seed)
    rows=[]
    mid=None
    for step,phase in enumerate(phases):
        exposed={a:phase[a] for a in ("fit","validation")}
        y=phase["labels"]
        labels=seal(ev,step,"observed_fit_validation",exposed,{"observation_contract":"purchased_both_actions"},
                    lambda:{a:[[x,y[x]] for x in states] for a,states in exposed.items()})
        result=call("learn",**labels)
        if step==3 and mid is not None:
            before=rst
            with launch(MOUNTS,WORKER,state=out/"checkpoint.json") as (restored,_):
                guard(restored)
                corrupt=rejected(lambda:restored("restore",sha="f"*64),"state hash mismatch")
                check(restored("restore",sha=mid["sha256"])==digest(before),"checkpoint identity")
                check(restored("learn",**labels)==result and restored("state")==call("state"),"next update mismatch")
            recovery={"checkpoint":mid,"wrong_hash_rejected":corrupt,"same_rng_and_next_state":True,
                      "exact_predictions_and_actions":True}
        hold=phase["hold"]
        dev={a:[p[x] for x in hold] for a,p in result["predictions"].items()}
        choices={k:[int(p>=.5) for p in v] for k,v in dev.items()}
        actual=np.asarray(seal(ev,step+1,"heldout",hold,{"predictions":dev,"actions":choices},
                               lambda:[y[x] for x in hold]))
        record={a:{"regret":float(np.mean(np.asarray(choices[a])!=actual)),
                   "mse":float(np.mean((np.asarray(v)-actual)**2))} for a,v in dev.items()}
        rows.append({"stage":step,"trace":result["trace"],"scores":record,"forecast_digest":digest(result["predictions"])})
        if index==0 and step==2:
            rst=call("state")
            mid=state_file(out/"checkpoint.json",rst)
    state=call("state")
    return {"kind":kind,"rounds":rows,"restore":recovery if mid else None,"actions_budget":580},state


def policy_trial(ev,call,root,index):
    kind,anchor,training,current=policies(root,index)
    order=("same","shift") if index%2 else ("shift","same")
    retrieve=lambda pairs:[[e["x"],e["paired"]] for e in pairs]
    public={"anchor":[e["x"] for e in anchor],
            "past":[[{k:[e["x"] for e in v] for k,v in task.items()} for task in training[m]] for m in order],
            "current":{k:[e["x"] for e in v] for k,v in current.items() if k!="hold"}}
    packet=seal(ev,0,"paid_fit_and_probe",public,{"observations_available_only_after_purchase":True},lambda:{
        "anchor":retrieve(anchor),"past":[[{k:retrieve(v) for k,v in item.items()} for item in training[m]] for m in order],
        "current":{a:retrieve(v) for a,v in current.items() if a!="hold"}})
    packet["parts_sha"]=digest(packet)
    packet["evaluation"]=[x["x"] for x in current["hold"]]
    r=call("policy",packet=packet,seed=int(digest(["policy",root])[:15],16))
    y=np.asarray(seal(ev,1,"heldout_choices",packet["evaluation"],{
        "forecasts":r["outcomes"],"choices":r["trace"]},lambda:[e["mean"] for e in current["hold"]]))
    scores={}
    for k,v in r["outcomes"].items():
        a=np.asarray(v).argmax(axis=1)
        scores[k]=float(np.mean(y.max(axis=1)-y[np.arange(len(y)),a]))
    trace={}
    for cell,diag in r["trace"].items():
        i,ss,u,pp=cell.split("-")
        label=f"{order[int(i)]}-{ss}-{u}-{pp}"
        score={k:scores[diag[k]] for k in ("fixed","equal_budget_current_only","f4","f5","shrink","shuffled")}
        trace[label]={**diag,"scores":score}
    return {"kind":kind,"regret":scores,"trace":trace,"actions_budget":1448},r


def run(panel,root,index,out,sig):
    t,cpu=monotonic(),process_time()
    evaluator=Evaluation("edison",sig,{"panel":panel,"root":root},out)
    evaluator.evaluator_sha=sig
    with launch(MOUNTS,WORKER) as (call,cost):
        boundary=guard(call)
        if panel=="structure":
            result,state=graph_trial(evaluator,call,root,index,out)
        else:
            result,state=policy_trial(evaluator,call,root,index)
        storage=state_file(out/"state.json",state)
    elapsed=monotonic()-t
    check(elapsed<=60 and cost["rss"]<=256*1024 and storage["bytes"]<=1024**2,"resource ceiling")
    return {"root":root,"panel":panel,"index":index,"result":result,"state":storage,
            "boundary":boundary,"cost":cost|{"evaluator_cpu":process_time()-cpu,"wall":elapsed},
            "journal":evaluator.registry.history(),"bad_receipt_rejected":evaluator.probes["bad_receipt_rejected"],
            "status":"COMPLETED"}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--panel",choices=("structure","policy"))
    p.add_argument("--output",type=Path)
    p.add_argument("--recover-from",type=Path)
    args=p.parse_args()
    frozen=stamp()
    if args.freeze:
        print(encode(frozen).decode())
        return
    check(frozen==read(HERE/"frozen.json"),"freeze mismatch")
    args.output.mkdir(parents=True,exist_ok=False)
    for index,root in enumerate(frozen["roots"][args.panel]):
        if args.recover_from:
            original=args.recover_from/str(root)/"result.json"
            if original.is_file() and read(original)["status"]=="COMPLETED":
                continue
        out=args.output/str(root)
        out.mkdir()
        try:
            result=run(args.panel,root,index,out,digest(frozen))
        except Exception as exc:
            result={"root":root,"panel":args.panel,"index":index,"status":"TECHNICAL_FAILURE",
                    "failure":type(exc).__name__+": "+str(exc)}
        (out/"result.json").write_bytes(encode(result)+b"\n")
        print(root,result["status"],result.get("failure",""),flush=True)


if __name__=="__main__":
    main()
