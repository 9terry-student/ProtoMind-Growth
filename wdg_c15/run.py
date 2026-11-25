"""Sealed diagnosis, actual chosen-action tests and continuation of one real checkpoint."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from wdg01a.common import check, digest, encode
from wdg_c2.run_successor import Evaluation, rejected
from wdg_c4.runtime import ROOT, RUNTIME
from wdg_c7.run import launch, read
from wdg_c13.run import guard, h, save, seal
from wdg_c15.world import FAMILIES, PATHS, ROOTS, World, design, lineage

HERE = Path(__file__).resolve().parent
BINDS = ("wdg_c15/worker.py", "wdg_c15/learner.py", "wdg_c14/learner.py")


def freeze():
    files = (*BINDS,"wdg_c15/run.py","wdg_c15/world.py","wdg_c15/PREREGISTRATION_KO.md",
             "wdg_c13/run.py","wdg_c7/run.py","wdg01a/common.py","wdg01a/registry.py","wdg_c2/run_successor.py",
             "wdg01b/session.py","wdg_multicore/isolation.py","wdg_multicore/contract.py","wdg_c4/runtime.py")
    return {"source":{f:h((ROOT/f).read_bytes()) for f in files},"roots":ROOTS,"runtime":{
        "python":h((RUNTIME/"portable/bin/python3.13").read_bytes()),"numpy":np.__version__,
        "numpy_bin":h(Path(np._core._multiarray_umath.__file__).read_bytes()),"bwrap":h(Path("/usr/bin/bwrap").read_bytes())}}


def obtain(ev,w,phase,key,paths,after,call=None):
    starts = w.starts(key,len(paths))
    signs = np.random.default_rng([w.d.root,key,5741]).choice((-1,1),len(paths)).tolist()
    lock = {"starts":starts,"planned_actions":paths}
    if call:
        lock["predicted_before_update"] = call("prior",starts=starts,paths=paths)
    traces = seal(ev,phase,lock,lambda:[
        w.run(x,p,after,z) for x,p,z in zip(starts,paths,signs,strict=True)])
    return [{"start":t[0],"path":list(p),"end":t[-1]} for t,p in zip(traces,paths,strict=True)]


def assess(ev,w,tag,x,y,forecasts,after):
    hidden = after and w.d.family=="hidden_contact"

    def outcomes():
        records = []
        for i,(s,goal) in enumerate(zip(x,y,strict=True)):
            signs = (-1,1) if hidden else ((1 if i % 2 else -1),)
            truth = [[w.run(s,p,after,eta) for p in PATHS] for eta in signs]
            best = np.argmin(np.mean([np.mean((np.array([t[-1] for t in row])-goal)**2,axis=1)
                                     for row in truth],axis=0))
            for eta,reference in zip(signs,truth,strict=True):
                cost = np.mean((np.array([t[-1] for t in reference])-goal)**2,axis=1)
                actual = {}
                for arm,f in forecasts.items():
                    action = f["decision"][i]
                    obs = w.run(s,PATHS[action],after,eta)
                    check(obs==reference[action],"physical chosen path")
                    actual[arm] = {"path":list(PATHS[action]),"trace":obs,"choice":action,
                                   "cost":float(cost[action]),"regret":float(cost[action]-cost[best])}
                records.append({"i":i,"eta":eta,"reference":reference,"best":int(best),"actual":actual,
                                "in_scope":[w.signatures(s,p)["affected"] if after else False for p in PATHS]})
        return records

    data = seal(ev,tag,{"starts":x,"goals":y,"predictions":forecasts},outcomes)
    result = {}
    for arm,p in forecasts.items():
        errors = np.array([np.mean((np.array(p["terminal"][r["i"]])-np.array([z[-1] for z in r["reference"]]))**2,
                                    axis=1) for r in data])
        mask = np.array([r["in_scope"] for r in data])
        result[arm] = {"mse":float(errors.mean()),"unaffected_mse":float(errors[~mask].mean()),
                       "unseen_order_mse":float(errors[:,-1].mean()),
                       "regret":float(np.mean([r["actual"][arm]["regret"] for r in data])),
                       "cost":float(np.mean([r["actual"][arm]["cost"] for r in data]))}
    null_floor = None
    if hidden:
        truth = np.array([[z[-1] for z in r["reference"]] for r in data])
        null_floor = float(np.mean((truth[::2]-truth[1::2])**2)/4)
        check(all(r["mse"]>=null_floor-1e-9 for r in result.values()),"hidden-sign floor")
    if after:
        check(result["selective"]==result["restored"]==result["sham"] and result["blocked"]==result["held"],
              "actual sham restore")
    return result,null_floor


def trial(i,out,stamp):
    d = design(i)
    w = World(d)
    ev = Evaluation("selective_revision",stamp,asdict(d),out)
    ev.evaluator_sha = stamp
    start,cpu = monotonic(),process_time()
    with launch(BINDS,BINDS[0]) as (call,cost):
        boundary = guard(call)
        call("init",seed=int(digest(["wdg-c15",d.root])[:15],16))
        source = obtain(ev,w,"source",8732,[(a,) for a in range(3) for _ in range(32)],False)
        source_sha = call("learn",rows=source)
        before_x,before_y = w.starts(8901,12),w.targets(12)
        pre = call("forecast",starts=before_x,goals=before_y,phase="archive")
        pre_result,_ = assess(ev,w,"old_before",before_x,before_y,pre,False)
        if i==0:
            checkpoint = call("state")
            ck = save(out/"checkpoint.json",checkpoint)
        singles = obtain(ev,w,"diagnose_singles",8781,[(a,) for a in range(3) for _ in range(12)],True,call)
        pairs = obtain(ev,w,"diagnose_pairs",8796,[p for p in PATHS[:4] for _ in range(16)],True,call)
        update,edit = call("update",singles=singles,pairs=pairs)
        x,y = w.starts(8874,24),w.targets(24)
        preds = call("forecast",starts=x,goals=y,phase="after")
        check(preds["selective"]==preds["restored"]==preds["sham"] and preds["blocked"]==preds["held"],
              "prediction sham and restore")
        scores,lo = assess(ev,w,"adapted",x,y,preds,True)
        restored = call("forecast",starts=before_x,goals=before_y,phase="archive")
        past,_ = assess(ev,w,"old_restored",before_x,before_y,restored,False)
        check(restored==pre and past==pre_result,"actual archive restoration")
        state = call("state")
        restore = None
        if i==0:
            with launch(BINDS,BINDS[0],state=out/"checkpoint.json") as (other,_):
                guard(other)
                wrong = rejected(lambda:other("restore",stamp="0"*64),"checkpoint hash mismatch")
                check(wrong and other("restore",stamp=ck["sha256"])==source_sha and other("state")==checkpoint,
                      "recovered source")
                check(other("update",singles=singles,pairs=pairs)==[update,edit] and other("state")==state,
                      "next update, candidates, RNG or weights")
                check(other("forecast",starts=x,goals=y,phase="after")==preds,"restored next forecast and action")
            restore = {"checkpoint":ck,"damaged_hash_rejected":wrong,"source_and_sequence":True,
                       "rng_candidates_and_update":True,"prediction_and_action":True}
        saved = save(out/"state.json",state)
        phases = call("cost")
    check(monotonic()-start<90 and cost["rss"]<=256*1024 and saved["bytes"]<=1024**2,"resource ceiling")
    domain = {"chosen":edit["kind"],"target":edit.get("target"),"old_sha":digest(state["old"]),
              "old_source_state_sha":source_sha,"original_unchanged":True,
              "wrong_is_non_equiv":preds["selective"]["terminal"]!=preds["wrong"]["terminal"],
              "changed_actions":{k:sum(a!=b for a,b in zip(preds["selective"]["decision"],preds[k]["decision"],strict=True))
                                 for k in ("blocked","wrong")}}
    return {"root":d.root,"index":i,"family":d.family,"lineage":lineage(d),"status":"COMPLETED",
            "scores":scores,"selection":domain,"null_floor":lo,"state":saved,"restoration":restore,
            "archive_old":pre_result,"archive_restored":past,"physical_steps":w.steps,
            "boundary":boundary,"bad_receipt_rejected":ev.probes["bad_receipt_rejected"],
            "telemetry":cost|{"evaluator_cpu":process_time()-cpu,"operations_cpu":phases,"wall_s":monotonic()-start},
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
    check(digest(code)==digest(read(HERE/"frozen.json")),"frozen code mismatch")
    a.output.mkdir(parents=True,exist_ok=False)
    for i,root in enumerate(ROOTS):
        if design(i).family!=a.family:
            continue
        if a.recover_from:
            p=a.recover_from/str(root)/"result.json"
            if p.is_file() and read(p)["status"]=="COMPLETED":
                continue
        output=a.output/str(root)
        output.mkdir()
        try:
            result=trial(i,output,digest(code))
        except Exception as exc:
            result={"root":root,"index":i,"status":"TECHNICAL_FAILURE","error":type(exc).__name__+": "+str(exc)}
        save(output/"result.json",result)
        print(root,result["status"],result.get("error",""),flush=True)


if __name__=="__main__":
    main()
