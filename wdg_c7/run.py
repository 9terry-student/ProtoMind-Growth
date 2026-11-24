
"""F2 independent world generator, isolated learner and sealed outcome evaluator."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryFile
from time import monotonic, process_time

import numpy as np
from wdg01a.common import check, digest, encode
from wdg01b.session import Session, command
from wdg_c2.run_successor import Evaluation, rejected
from wdg_c4.runtime import ROOT,RUNTIME
from wdg_c7.world import World

HERE=Path(__file__).resolve().parent
MAIN_FILES=("run.py","worker.py","model.py","world.py","design.json","PREREGISTRATION_KO.md")
BIND_FILES=("wdg01a/common.py","wdg_multicore/__init__.py","wdg_multicore/contract.py","wdg_multicore/isolation.py")


def read(path):
    return json.loads(path.read_bytes())


def freeze():
    local=[HERE/f for f in MAIN_FILES]+[ROOT/f for f in (*BIND_FILES,"wdg01b/session.py","wdg_c2/run_successor.py",
                                                       "wdg01a/registry.py","wdg_c4/runtime.py")]
    h=lambda p:sha256(p.read_bytes()).hexdigest()
    out={p.relative_to(ROOT).as_posix():h(p) for p in local if p.is_file()}
    return {"code":out,"runtime":{"python":h(RUNTIME/"portable/bin/python3.13"),"bwrap":h(Path("/usr/bin/bwrap")),
                                  "numpy":h(Path(np._core._multiarray_umath.__file__)),"version":np.__version__}}


@contextmanager
def launch(files, main, state=None, payload=None):
    mounts={RUNTIME:"/runtime"}
    mounts.update({ROOT/f:"/repo/"+f for f in (*BIND_FILES,*files)})
    if state is not None:
        mounts[state]="/state/input.json"
    if payload is not None:
        mounts[payload]="/payload"
    args=command(mounts)[:-3]+["--setenv","HOME","/tmp","--setenv","OMP_NUM_THREADS","1",
            "--setenv","OPENBLAS_NUM_THREADS","1","/runtime/portable/bin/python3.13","-IBu","/repo/"+main]
    with TemporaryFile() as err, subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err) as child:
        sess=Session(child,err)
        info={}
        def call(op,**kw):
            r=sess.call({"op":op,**kw})
            if "error" in r:
                raise RuntimeError(r["error"])
            info.update(cpu=r["cpu"],rss=r["rss"])
            return r["value"]
        try:
            yield call,info
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def learner(state=None):
    return launch(("wdg_c7/model.py","wdg_c7/worker.py"),"wdg_c7/worker.py",state)


def boundary(call):
    d=call("boundary")
    check(d["mount"]!=os.readlink("/proc/self/ns/mnt"),"shared mount boundary")
    rejected_packet=rejected(lambda:call("predict",obs=[{"secret_world":3}]),"InformationLeakageError")
    check(rejected_packet,"hidden-key negative test failed")
    return {**d,"secret_ingress_rejected":rejected_packet}


def reveal(ev, state, rows, forecast, paired):
    obs=[r["obs"] for r in rows]
    lock=ev.lock(state,{"observations":obs,"forecasts":forecast,
                        "action_origin":"EXTERNAL_RESEARCH_AGENT" if paired else "EXPERIENCE_FITTED_POLICY"})
    if paired:
        return ev.release(lock,lambda:[r["y"] for r in rows])
    actions={k:np.asarray(v).argmax(axis=1).tolist() for k,v in forecast["values"].items()}
    return ev.release(lock,lambda:[{"context":r["context"],"expected":r["mean"],
                                  "action_outcomes":{k:[a[i],r["y"][a[i]]] for k,a in actions.items()}}
                                 for i,r in enumerate(rows)])


def evaluate(ev, state, call, world, label, attempt, changed=False):
    rows=world.sample("test",40,attempt,changed)
    forecasts=call("predict",obs=[r["obs"] for r in rows])
    truth=reveal(ev,state,rows,{**forecasts,"evaluation_scope":label},False)
    ys=np.asarray([r["expected"] for r in truth])
    context=np.asarray([r["context"] for r in truth])
    metrics={}
    for k, values in forecasts["values"].items():
        predictions=np.asarray(values)
        actions=predictions.argmax(axis=1)
        regret=ys.max(axis=1)-ys[np.arange(len(ys)),actions]
        mse=np.mean((predictions-ys)**2,axis=1)
        metrics[k]={"mean_regret":float(regret.mean()),"mse":float(mse.mean()),
                    "mse_by_context":{str(int(c)):float(mse[context==c].mean()) for c in np.unique(context)},
                    "regret_by_context":{str(int(c)):float(regret[context==c].mean()) for c in np.unique(context)},
                    "observed_payoff":float(np.mean([r["action_outcomes"][k][1] for r in truth]))}
    return metrics


def fitdata(rows, ys):
    return [[r["obs"],y] for r,y in zip(rows,ys,strict=True)]


def run_root(out,spec,code,cfg):
    t0, cpu=monotonic(),process_time()
    ev=Evaluation("edison",code,spec,out)
    ev.evaluator_sha=code
    world=World(spec["root"],spec["kind"],spec["family"])
    with learner() as (call,cost):
        b=boundary(call)
        a=world.sample("anchor",28)
        ys=reveal(ev,{"revision":0},a,{"kind":"cold","predictions":[[0.,0.]]*28},True)
        call("initialize",seed=spec["root"]+751,rows=fitdata(a,ys))
        scores={"anchor":evaluate(ev,{"revision":28},call,world,"anchor",0)}
        records=[]
        for step in range(2):
            s=call("state")
            p=world.sample("proposal",12,step)
            px=[r["obs"] for r in p]
            py=reveal(ev,s,p,call("predict",obs=px),True)
            proposal=call("propose",rows=fitdata(p,py))
            before=call("state")
            v=world.sample("validation",32,step)
            vx=[r["obs"] for r in v]
            forecast=call("preview",obs=vx)
            if step==0:
                check(rejected(lambda:call("preview",obs=vx),"one prospective look"),"second candidate look allowed")
            vy=reveal(ev,before,v,forecast,True)
            if step==0:
                bad=dict(forecast)
                bad["input_sha256"]="0"*64
                check(rejected(lambda:call("decide",obs=vx,forecast=bad,outcomes=vy),"unsealed validation forecast"),
                      "tampered forecast passed")
            verdict=call("decide",obs=vx,forecast=forecast,outcomes=vy)
            check(not ({tuple(x) for x in px}&{tuple(x) for x in vx}),"candidate/validation data overlap")
            records.append({"proposal":proposal,"verdict":verdict,"fit_input_sha":digest(px),"validation_input_sha":digest(vx)})
            scores[str(step+1)]=evaluate(ev,call("state"),call,world,f"post-validation-{step}",step)
            if step==0:
                scores["sensor_flip"]=evaluate(ev,call("state"),call,world,"sensor-flip",step,True)
        s=call("state")
        raw=encode(s)
        fname=out/"state.json"
        with fname.open("xb") as f:
            f.write(raw)
        restored=None
        if spec["root"]==cfg["restore_root"]:
            next_x=s["rows"][-8:]
            xs=[r[0] for r in next_x]
            expected=call("predict",obs=xs)
            with learner(fname) as (other,_):
                boundary(other)
                bad=rejected(lambda:other("restore",sha256="0"*64),"state byte mismatch")
                revision=other("restore",sha256=sha256(raw).hexdigest())
                check(bad and other("state")==s and other("predict",obs=xs)==expected,"restore behavior mismatch")
                restored={"full_weights_and_memory_exact":True,"forecast_and_argmax_exact":True,
                          "bad_hash_rejected":bad,"revision":revision}
        stats=cost.copy()
    check(monotonic()-t0<=cfg["root_wall"] and stats["rss"]<=cfg["learner_rss"],"resource bound")
    return {**spec,"status":"COMPLETED","scores":scores,"attempts":records,"bank":s["bank"],
            "state":{"sha256":sha256(raw).hexdigest(),"bytes":len(raw)},"restored":restored,
            "journal":ev.registry.history(),"isolation":b,
            "cost":{**stats,"wall":monotonic()-t0,"evaluator_cpu":process_time()-cpu}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--output",type=Path)
    p.add_argument("--root",type=int)
    a=p.parse_args()
    f=freeze()
    if a.freeze:
        print(json.dumps(f,indent=2))
        return
    check(f==read(HERE/"frozen.json"),"preregistration mismatch")
    cfg=read(HERE/"design.json")
    a.output.mkdir(parents=True,exist_ok=False)
    if a.root is not None:
        check(a.root in [r["root"] for r in cfg["roots"]],"unregistered root")
    for spec in cfg["roots"]:
        if a.root is not None and a.root!=spec["root"]:
            continue
        out=a.output/str(spec["root"])
        out.mkdir()
        try:
            r=run_root(out,spec,digest(f),cfg)
        except Exception as e:
            r={**spec,"status":"TECHNICAL_FAILURE","error":type(e).__name__+": "+str(e)}
        (out/"result.json").write_bytes(encode(r)+b"\n")
        print(spec["root"],r["status"],r.get("error",""),flush=True)


if __name__=="__main__":
    main()
