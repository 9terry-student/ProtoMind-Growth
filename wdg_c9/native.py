"""Evaluator-side native component experiment. No evaluator code or world is mounted."""
import argparse
import ast
from base64 import b64decode
from hashlib import sha256
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,process_time
import numpy as np
from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation,extract,git,rejected
from wdg_c4.runtime import ROOT,RUNTIME
from wdg_c7.run import launch,read
from wdg_c9.native_world import h_world,t_world

HERE=Path(__file__).resolve().parent
PINS={"h012":"9cfcb480f228b28de4d746c76ef04bde8240e93a","q017":"67f8b23507fa52a086bd38f5cdaa5e30bc33b88e"}
FILES={"h012":["p18_adaptive_core_h012/core.py","p18_adaptive_core_h012/study.py"],
       "q017":["inquiry_010/core.py","inquiry_014/policy.py","inquiry_015/policy.py","inquiry_016/policy.py",
               "inquiry_017/policy.py","inquiry_017/store.py"]}
ROOTS={"h012":[1000073610211+53*i for i in range(8)],"q017":[1000081211467+59*i for i in range(8)]}
NATIVE_TOOL="wdg_c9/native_worker.py"


def h(blob):
    return sha256(blob).hexdigest()


def fingerprint(track):
    files=["wdg_c9/native.py",NATIVE_TOOL,"wdg_c9/native_world.py","wdg_c9/NATIVE_PREREGISTRATION_KO.md",
           "wdg_c7/run.py","wdg_c2/run_successor.py","wdg01b/session.py","wdg_multicore/contract.py"]
    deps={"python":h((RUNTIME/"portable/bin/python3.13").read_bytes()),"bwrap":h(Path("/usr/bin/bwrap").read_bytes()),
          "numpy":np.__version__,"numpy_numeric":h(Path(np._core._multiarray_umath.__file__).read_bytes())}
    if track=="h012":
        import torch
        deps["torch"]=torch.__version__
        deps["torch_native"]=h(Path(torch._C.__file__).read_bytes())
    return {"pin":PINS[track],"root_order":ROOTS[track],"package":deps,
            "code":{f:h((ROOT/f).read_bytes()) for f in files},
            "inputs":{f:h(git("show",PINS[track]+":"+f)) for f in FILES[track]}}


def launch_worker(payload,state=None):
    return launch((NATIVE_TOOL,),NATIVE_TOOL,state=state,payload=payload)


def boundary(call):
    surface=call("boundary")
    check(surface["mount"]!=os.readlink("/proc/self/ns/mnt"),"same namespace")
    check(rejected(lambda:call("init",secret_context=10),"InformationLeakageError"),"ingress accepted")
    return surface|{"blocked_private_ingress":True}


def record(ev,revision,public,forecast,private):
    request=ev.lock({"revision":revision},{"observations":public,"forecast":forecast})
    return ev.release(request,lambda:private)


def score_h(pred,truth):
    expect=np.asarray([x["y"] for x in truth])
    out={}
    for k,(forecast,next_forecast) in pred.items():
        arr=np.asarray(forecast)
        regrets=expect[:,0].reshape(-1,3)
        chosen=arr[:,0].reshape(-1,3).argmax(axis=1)
        gap=regrets.max(axis=1)-regrets[np.arange(len(chosen)),chosen]
        out[k]={"regret":float(gap.mean()),"success":float((gap<1e-8).mean()),
                "mse":float(np.mean((arr-expect)**2)),
                "transition_mse":float(np.mean((np.asarray(next_forecast)-np.asarray([s["x_next"] for s in truth]))**2))}
    return out


def p18(call,ev,i,root):
    world=h_world(root,i)
    def expose(n,new,label,repeated=False):
        visible,hidden=world(n,new,repeated)
        result=record(ev,0,visible,{"protocol":label},hidden)
        return [x|y for x,y in zip(visible,result,strict=True)]
    warm=expose(96,False,"warm")
    cal=expose(24,False,"calibration",True)
    initial=call("init",track="h012",seed=(root%2**31),warm=warm,cal=cal)
    menu,truth=world(48,True)
    proposals=call("h_probe",menu=menu)
    choice={k:[i for i,_ in v] for k,v in proposals.items()}
    response=record(ev,1,menu,proposals,{k:[truth[i] for i in idx] for k,idx in choice.items()})
    updates={}
    updates_from={}
    for k,idx in choice.items():
        rows=[menu[j]|y for j,y in zip(idx,response[k],strict=True)]
        updates_from[k]=digest(rows)
        updates[k]=call("h_revise",arm=k,selected=rows)
    scores={}
    for label,new in (("old",False),("new",True)):
        observations,truth=world(24,new,goals=True)
        f=call("h_predict",rows=observations)
        found=record(ev,2,observations,f,truth)
        scores[label]=score_h(f,found)
    return {"initial":initial,"selection":choice,"updates":updates,"update_datasets":updates_from,"scores":scores,
            "overlap_with_full":{v:len(set(choice[v])&set(choice["full"])) for v in ("blocked","random")}},("h_predict",{"rows":observations})

def loss(p,y):
    q=max(1e-10,min(p,1-1e-10))
    return -math.log(q if y else 1-q)


def trackb(call,ev,i,root):
    sources,stages=t_world(root,i)
    public=[[[x for x,_ in batch] for batch in task] for task in sources]
    revealed=record(ev,0,public,{"protocol":"source_approval"},sources)
    learned=call("init",track="q017",sources=revealed)
    report=[]
    for entry in stages:
        phase=entry["phase"]
        x=entry["obs"]
        truth=entry["truth"]
        train=record(ev,phase-1,x,{"protocol":"target_fit"},[[j,truth[j]] for j in x])
        preds=call("t_fit",rows=train,phase=phase)
        labels=record(ev,phase,list(range(64)),preds,truth)
        allowed=set(range(64))-set(x)-set(entry["novel"])
        masks={"seen_combination":sorted(allowed)}
        if entry["novel"]:
            masks["novel_combination"]=entry["novel"]
        report.append({"phase":phase,"unique_fit":len(set(x)),"score":{tag:{
            k:float(np.mean([loss(preds[k][j],labels[j]) for j in subset])) for k in preds}
            for tag,subset in masks.items()},"eval_masks":masks})
    return {"source_learning":learned,"stages":report},("t_last",{})


def resolve(args,track,payload,code,i,root,folder):
    before,cpu=monotonic(),process_time()
    ev=Evaluation(track,code,{"root":root,"index":i},folder)
    ev.evaluator_sha=code
    with launch_worker(payload) as (call,cost):
        b=boundary(call)
        sci,method=(p18 if track=="h012" else trackb)(call,ev,i,root)
        snapshot=call("export")
        raw=b64decode(snapshot.pop("bytes"))
        check(len(raw)<=1_300_000 and h(raw)==snapshot["sha256"],"state hash or size")
        state_file=folder/"state.bin"
        state_file.write_bytes(raw)
        restored=None
        if i==0:
            method_name,fields=method
            compare=call(method_name,**fields)
            with launch_worker(payload,state_file) as (fresh,extra):
                boundary(fresh)
                bad=rejected(lambda:fresh("restore",sha256="0"*64),"corrupt state")
                restored=fresh("restore",sha256=snapshot["sha256"])
                check(restored==snapshot["semantic"] and fresh(method_name,**fields)==compare,"restore mismatch")
                restored={"semantic":restored,"corrupt_rejected":bad,"output_exact":True,"cpu":extra["cpu"],"rss":extra["rss"]}
    wall=monotonic()-before
    check(wall<=120 and cost["rss"]<768*1024,"compute limit")
    return {"root":root,"track":track,"index":i,"status":"COMPLETED","science":sci,
            "boundary":b,"state":snapshot|{"bytes":len(raw)},"restore":restored,
            "runtime":cost|{"evaluator_cpu":process_time()-cpu,"wall":wall},
            "journal":ev.registry.history(),"hmac_live_verified":True}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--track",choices=(*PINS,),required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--only",type=int)
    a=p.parse_args()
    f=fingerprint(a.track)
    if a.freeze:
        print(encode(f).decode())
        return
    check(f==read(HERE/f"native_{a.track}_frozen.json"),"native freeze drift")
    a.output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="wdg-c9-component-") as mount:
        payload=Path(mount)
        extract(PINS[a.track],FILES[a.track],payload)
        if a.track=="h012":
            orig=payload/FILES[a.track][-1]
            content=orig.read_text(encoding="utf-8")
            spec=next(n for n in ast.parse(content).body if isinstance(n,ast.FunctionDef) and n.name=="select")
            (payload/"native_select.py").write_text(ast.get_source_segment(content,spec),encoding="utf-8")
            orig.unlink()
        for i,root in enumerate(ROOTS[a.track]):
            if a.only is not None and root!=a.only:
                continue
            folder=a.output/str(root)
            folder.mkdir()
            try:
                record=resolve(a,a.track,payload,digest(f),i,root,folder)
            except Exception as exc:
                record={"root":root,"index":i,"track":a.track,"status":"TECHNICAL_FAILURE","error":type(exc).__name__+": "+str(exc)}
            (folder/"result.json").write_bytes(encode(record)+b"\n")
            print(root,record["status"],record.get("error",""),flush=True)


if __name__=="__main__":
    main()
