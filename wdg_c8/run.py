
"""Independent evaluator, frozen F3 execution and restore proof."""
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
from wdg_c8.world import World

HERE=Path(__file__).resolve().parent


def learner(state=None):
    return launch(("wdg_c8/model.py","wdg_c8/worker.py"),"wdg_c8/worker.py",state)


def freeze():
    files=[str((HERE/x).relative_to(ROOT)) for x in ("model.py","worker.py","run.py","world.py","design.json",
                                                      "PREREGISTRATION_KO.md")]
    files.extend(("wdg_c7/run.py","wdg01a/common.py","wdg01b/session.py","wdg_c2/run_successor.py",
                  "wdg_c4/runtime.py","wdg_multicore/contract.py","wdg_multicore/isolation.py"))
    h=lambda p:sha256(p.read_bytes()).hexdigest()
    return {"code":{Path(x).as_posix():h(ROOT/x) for x in files},
            "runtime":{"numpy":np.__version__,"numpy_blob":h(Path(np._core._multiarray_umath.__file__)),
                       "python":h(RUNTIME/"portable/bin/python3.13"),"bubblewrap":h(Path("/usr/bin/bwrap"))}}


def boundary(call):
    b=call("boundary")
    check(b["mount"]!=os.readlink("/proc/self/ns/mnt"),"same mount")
    check(rejected(lambda:call("predict",obs=[{"secret_law":1}]),"InformationLeakageError"),"secret accepted")
    return {**b,"secret_key_rejected":True}


def paired(ev,s,rows,label,pred):
    xs=[r["x"] for r in rows]
    y=ev.release(ev.lock(s,{"scope":label,"observations":xs,"forecast":pred}),
                 lambda:[r["paired"] for r in rows])
    return xs,y


def assess(ev,s,world,phase,label,call):
    rows=world.rows(phase,80)
    xs=[r["x"] for r in rows]
    forecast=call("predict",obs=xs)
    actions={k:np.asarray(v).argmax(axis=1).tolist() for k,v in forecast["values"].items()}
    req=ev.lock(s,{"scope":label,"observations":xs,"forecast":forecast,"actions":actions})
    released=ev.release(req,lambda:{"expected":[r["mean"] for r in rows],"physical_scope":[r["scope"] for r in rows],
                                    "actions":{k:[r["paired"][a] for r,a in zip(rows,v,strict=True)]
                                               for k,v in actions.items()}})
    y=np.asarray(released["expected"])
    truth=np.asarray(released["physical_scope"])
    route=np.asarray(forecast["routes"])
    out={}
    for a,p in forecast["values"].items():
        p=np.asarray(p)
        opt=y.max(axis=1)
        loss=opt-y[np.arange(len(y)),actions[a]]
        out[a]={"regret":float(loss.mean()),"mse":float(np.mean((p-y)**2)),"optimal_actions":int((loss<=1e-10).sum()),
                "by_scope":{str(v):float(loss[truth==v].mean()) for v in sorted(set(truth.tolist()))},
                "actual_payoff":float(np.mean(released["actions"][a]))}
    return {"arms":out,"routes":{str(v):int((route==v).sum()) for v in sorted(set(route.tolist()))},
            "archive_use_on_physical_legacy":int(((route!=0)&(truth==0)).sum()),
            "archive_use_on_changed":int(((route!=0)&(truth!=0)).sum()),
            "true_legacy":int((truth==0).sum()),"n":len(truth)}


def run_root(cfg,spec,where,stamp):
    t0,cpu=monotonic(),process_time()
    ev=Evaluation("edison",stamp,spec,where)
    ev.evaluator_sha=stamp
    world=World(spec["root"],spec["kind"],spec["family"])
    diagnostics={}
    with learner() as (call,cost):
        b=boundary(call)
        x,y=paired(ev,{"revision":0},world.rows(0,96),"fit_A",{"cold_start":True})
        call("init",seed=spec["root"]+91,rows=list(map(list,zip(x,y,strict=True))))
        diagnostics["A"]=assess(ev,call("state"),world,0,"held_A",call)
        for stage in (1,2):
            prior=call("state")
            p=world.rows(stage,36)
            obs=[r["x"] for r in p]
            x,y=paired(ev,prior,p,f"fit_{stage}",call("predict",obs=obs))
            call("propose",rows=list(map(list,zip(x,y,strict=True))))
            v=world.rows(stage,32)
            obs=[r["x"] for r in v]
            pred=call("validation",obs=obs)
            check(rejected(lambda:call("validation",obs=obs),"one look only"),"look budget")
            sxs,sy=paired(ev,call("state"),v,f"confirm_{stage}",pred)
            check(not ({tuple(i) for i in x}&{tuple(i) for i in sxs}),"fit/validation overlap")
            damaged={**pred,"obs_sha":"x"}
            check(rejected(lambda:call("decide",obs=obs,pred=damaged,outcomes=sy),"unsealed"),"mutated forecast accepted")
            call("decide",obs=obs,pred=pred,outcomes=sy)
            diagnostics[str(stage)]=assess(ev,call("state"),world,stage,f"held_{stage}",call)
        s=call("state")
        raw=encode(s)
        dest=where/"state.json"
        with dest.open("xb") as f:
            f.write(raw)
        receipt={"sha256":sha256(raw).hexdigest(),"bytes":len(raw)}
        restore=None
        if spec["root"]==cfg["restore_root"]:
            probe=[t[0] for t in s["rows"][-8:]]
            with learner(dest) as (other,_):
                boundary(other)
                check(rejected(lambda:other("restore",sha256="0"*64),"state checksum"),"checksum accepted")
                other("restore",sha256=receipt["sha256"])
                check(other("state")==s and other("predict",obs=probe)==call("predict",obs=probe),"restore behavior drift")
                restore={"exact_state":True,"exact_prediction_and_policy":True,"damage_rejected":True}
    check(monotonic()-t0<=60 and cost["rss"]<=250000,"budget")
    return {**spec,"status":"COMPLETED","isolation":b,"scores":diagnostics,"events":s["events"],
            "state":receipt,"restore":restore,"journal":ev.registry.history(),
            "cost":{**cost,"wall":monotonic()-t0,"eval_cpu":process_time()-cpu}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    f=freeze()
    if args.freeze:
        print(json.dumps(f,indent=2))
        return
    check(f==read(HERE/"frozen.json"),"frozen execution drift")
    args.output.mkdir(parents=True,exist_ok=False)
    cfg=read(HERE/"design.json")
    for case in cfg["roots"]:
        d=args.output/str(case["root"]);d.mkdir()
        try:
            r=run_root(cfg,case,d,digest(f))
        except Exception as e:
            r={**case,"status":"TECHNICAL_FAILURE","reason":type(e).__name__+": "+str(e)}
        (d/"result.json").write_bytes(encode(r)+b"\n")
        print(case["root"],r["status"],r.get("reason",""),flush=True)


if __name__=="__main__":
    main()
