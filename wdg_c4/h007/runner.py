"""New H007 roots with prospective locks, structure removal, and blinded native input."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory,TemporaryFile
from time import monotonic
import numpy as np

from wdg01a.common import check,digest,encode
from wdg01b.session import Session,command
from wdg_c2.run_successor import Evaluation,extract,git
from wdg_c4.runtime import ROOT,RUNTIME,SCIPY,validate_export

HERE=Path(__file__).resolve().parent
NATIVE=["p18_wdg02_h007/core.py","p18_wdg01_h006/core.py","p18_open_concept_h004/wire.py"]
WORLD=["p18_wdg01_h006/world.py","p18_wdg02_h007/world.py","p18_wdg02_h007/H007_PROTOCOL.json"]

def freeze():
    p=json.loads((HERE/"plan.json").read_bytes())
    h=lambda b:sha256(b).hexdigest()
    local=["runner.py","worker.py","plan.json","PREREGISTRATION_KO.md"]
    return {"source":p["source"],"native":{f:h(git("show",p["source"]+":"+f)) for f in NATIVE+WORLD},
            "files":{f:h((HERE/f).read_bytes()) for f in local},
            "main_runtime_sha256":h((HERE.parent/"frozen.json").read_bytes())}


@contextmanager
def worker(s,prior,egress,restore=None):
    egress.mkdir()
    files={s:"/payload",prior:"/prior",RUNTIME:"/runtime",SCIPY:"/deps"}
    paths=("wdg01a/common.py","wdg_multicore/contract.py","wdg_multicore/isolation.py",
           "wdg_multicore/__init__.py","wdg_c4/h007/worker.py")
    files.update({ROOT/n:"/repo/"+n for n in paths})
    if restore is not None: files[restore]="/incoming/state.bin"
    cmd=command(files)[:-3]+["--bind",str(egress.resolve()),"/export","--setenv","OMP_NUM_THREADS","1",
          "--setenv","OPENBLAS_NUM_THREADS","1","--setenv","USER","wdg","--setenv","HOME","/tmp",
          "/runtime/portable/bin/python3.13","-IBu","/repo/wdg_c4/h007/worker.py"]
    with TemporaryFile() as err, subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err) as p:
        session=Session(p,err)
        cost={}
        def ask(op,**fields):
            x=session.call({"operation":op,**fields})
            if "error" in x:raise RuntimeError(x["error"])
            cost.update(cpu=x["cpu"],rss=x["rss"])
            return x["result"]
        try:yield ask,cost
        finally:
            p.stdin.close()
            try:p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def assay(path,s,prior,family,seed,p,stamp):
    from p18_wdg02_h007.world import World
    start=monotonic()
    worlds={k:World(seed,family,k,p["budget"]) for k in "ABC"}
    ev=Evaluation("p18",stamp,[seed,family,"native-growth"],path)
    ev.evaluator_sha=stamp
    with worker(s,prior,path/"learner") as (w,cost):
        state=w("init",seed=seed+431)
        snapshots={}
        qtrace=[]
        snapshots["cold"]=state
        for k,world in worlds.items():
            rows=[]
            if k=="C":
                state=w("begin")
                snapshots["pre_target"]=state
            for t,menu in enumerate(world.menus):
                visible=world.encode(menu).tolist()
                question=w("question",xs=visible) if k=="C" else None
                i,a=question["selected"] if question else (t%len(visible),t%3)
                pre=digest(state)
                req=ev.lock(state,{"stage":k,"choice":[i,a],"public_obs":visible,"native_question":question})
                raw=menu[i]
                def reveal():
                    y=world.mean(raw,step=t)[a]+world.noise[t,i,int(world.actions[a])]
                    return {"y":y.tolist(),"x_next":world.encode(world.step_dynamics(raw,a,y)).tolist()}
                result=ev.release(req,reveal)
                row=[visible[i],a,result["y"]]
                rows.append(row)
                if k=="C":
                    state=w("observe",row=row,next_x=result["x_next"])
                    qtrace.append({"step":t,"before_state_sha256":pre,"row":row,"question":question,
                                   "after_growth":state["models"]["GROWTH_FULL"]["growth_trace"],
                                   "revision":state["models"]["GROWTH_FULL"]["revision_events"]})
            if k!="C":state=w("source",phase=k,rows=rows)
            snapshots[k]=state
        visible=worlds["C"].encode(worlds["C"].holdout).tolist()
        forecast=w("forecast",xs=visible)
        req=ev.lock(state,{"input":visible,"predictions":forecast})
        truth=ev.release(req,lambda:worlds["C"].mean(worlds["C"].holdout,step=worlds["C"].n_steps).tolist())
        losses={k:float(np.mean((np.asarray(v)-np.asarray(truth))**2)) for k,v in forecast.items()}
        stamp_file=w("save")
        ckpt=path/"learner/state.pkl"
        validate_export(ckpt,stamp_file)
        check(monotonic()-start<=p["wall_seconds"] and cost["rss"]<=p["rss_kib"],"resource cap")
    with worker(s,prior,path/"restore",restore=ckpt) as (w,recovery_cost):
        check(w("restore",sha=stamp_file["sha256"])==state,"H007 restored different state")
        check(w("forecast",xs=visible)==forecast,"H007 restored prediction drift")
    return {"status":"COMPLETED","family":family,"root":seed,"snapshots":snapshots,
            "queries":qtrace,"losses":losses,"journal":ev.registry.history(),"checkpoint":stamp_file,
            "restore_equivalent":True,"resources":{"learner":cost,"recovery":recovery_cost},"wall":monotonic()-start}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--output",type=Path)
    opts=parser.parse_args()
    if opts.freeze:
        print(json.dumps(freeze(),indent=2));return
    f=freeze()
    check(f==json.loads((HERE/"frozen.json").read_bytes()),"H007 preregistered source mismatch")
    p=json.loads((HERE/"plan.json").read_bytes())
    opts.output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as temp:
        temp=Path(temp)
        s,e=temp/"native",temp/"eval"
        extract(p["source"],NATIVE,s)
        extract(p["source"],WORLD,e)
        sys.path.insert(0,str(e))
        prior=temp/"prior.json"
        prior.write_bytes(encode(json.loads((e/WORLD[-1]).read_bytes())["growth_bounds"]))
        for family,seed in p["paired_cases"]:
            root=opts.output/str(seed);root.mkdir()
            try: result=assay(root,s,prior,family,seed,p,digest(f))
            except Exception as exc:result={"status":"TECHNICAL_FAILURE","root":seed,"family":family,"error":str(exc)}
            (root/"result.json").write_bytes(encode(result))
            print(seed,result["status"],result.get("error",""),flush=True)

if __name__=="__main__":main()
