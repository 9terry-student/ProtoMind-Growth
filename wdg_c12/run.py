"""Independent closed-loop acquisition, heldout evidence exchange, and restoration."""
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
from wdg_c12.learner import POLICIES
from wdg_c12.world import ACTIONS,Episode,FAMILIES,PAID_STEPS,ROOTS,spec,witness

HERE=Path(__file__).resolve().parent
BINDS=("wdg_c12/worker.py","wdg_c12/learner.py")
EXCHANGE=32
DEPLOY=24


def h(raw):
    return sha256(raw).hexdigest()


def freeze():
    files=(*BINDS,"wdg_c12/run.py","wdg_c12/world.py","wdg_c12/PREREGISTRATION_KO.md","wdg_c7/run.py",
           "wdg01a/common.py","wdg01a/registry.py","wdg_c2/run_successor.py","wdg01b/session.py",
           "wdg_multicore/isolation.py","wdg_multicore/contract.py","wdg_c4/runtime.py")
    return {"files":{p:h((ROOT/p).read_bytes()) for p in files},"roots":ROOTS,
            "runtime":{"python":h((RUNTIME/"portable/bin/python3.13").read_bytes()),
                       "numpy":np.__version__,"numpy_binary":h(Path(np._core._multiarray_umath.__file__).read_bytes()),
                       "bwrap":h(Path("/usr/bin/bwrap").read_bytes())}}


def save(path,x):
    raw=encode(x)
    with path.open("xb") as f:
        f.write(raw)
    return {"bytes":len(raw),"sha256":h(raw)}


def guard(call):
    d=call("boundary")
    check(d["ns"]!=os.readlink("/proc/self/ns/mnt"),"same role namespace")
    return d|{"private_input_rejected":rejected(lambda:call("init",secret_outcomes=1),"InformationLeakageError")}


def seal(ev,revision,op,payload,reveal):
    req=ev.lock({"revision":revision},{"operation":op,"inputs":payload})
    return ev.release(req,reveal)


def episodes(design,series,idx,keys):
    return {p:[Episode(design,series,i) for i in idx] for p in keys}


def execute(ev,env,prefixes,choices,idx,label,full,call):
    probe=seal(ev,idx,"sealed_probe_"+label,{"prefix":prefixes,"selection":choices},
               lambda:{p:[e.probe(t["action"]) for e,t in zip(branch,choices[p],strict=True)] for p,branch in env.items()})
    model_input={p:[{"seq":prefixes[i]+z,"probe":choices[p][i]["action"]} for i,z in enumerate(traces)]
                 for p,traces in probe.items()}
    pred=call("predict_all",rows=model_input,full=full) if label!="warm" else {
        "warm":[{"guess":1 if (idx+i)%2 else -1,"p":.5} for i in range(len(prefixes))]}
    won=seal(ev,idx,"sealed_terminal_"+label,{"sequences":model_input,"forecast":pred},lambda:{
        p:[e.finish(t["guess"]) for e,t in zip(branch,pred[p],strict=True)] for p,branch in env.items()})
    paid={p:[o|{"guess":t["guess"],"won":y} for o,t,y in zip(model_input[p],pred[p],won[p],strict=True)] for p in env}
    check(all(e.clock==PAID_STEPS and e.closed for v in env.values() for e in v),"unpaired cost")
    return paid,pred


def origins(env):
    rows={k:[e.wait_prefix() for e in batch] for k,batch in env.items()}
    first=next(iter(rows.values()))
    check(all(v==first for v in rows.values()),"unpaired prefix")
    return first


def evaluate(call,ev,design,kind,n):
    scores={p:[] for p in POLICIES}
    output=[]
    for idx in range(0,n,4):
        inds=list(range(idx,idx+4))
        env=episodes(design,203 if kind=="exchange" else 304,inds,POLICIES)
        x=origins(env)
        if kind=="exchange":
            choices={p:[{"action":i%ACTIONS} for i in inds] for p in POLICIES}
        else:
            choices=call("proposals",prefixes=x,indices=inds)
        actual,pred=execute(ev,env,x,choices,idx,kind,True,call)
        out=[]
        for p in POLICIES:
            for t,r in zip(pred[p],actual[p],strict=True):
                truth=(1+r["guess"]*(1 if r["won"] else -1))/2
                check(t["restored"]==t["p"],"state-neutral restore")
                err={name:(t[name]-truth)**2 for name in ("p","common","blocked","content_replaced","restored")}
                outcome={"cost":1-r["won"],"brier":err,"lags":{k:(v-truth)**2 for k,v in t["lag"].items()},
                         "non_equivalent":abs(t["p"]-t["content_replaced"])>1e-9,"probe":r["probe"],
                         "role":design.roles[r["probe"]]}
                scores[p].append(outcome)
                out.append({"policy":p,**outcome})
        output.append({"indices":inds,"scored":out})
    return scores,output


def trial(root,index,out,contract):
    design=spec(root,index)
    ev=Evaluation("active_observability",contract,asdict(design),out)
    ev.evaluator_sha=contract
    obs=witness(design)
    wall,cpu=monotonic(),process_time()
    restore=None
    history=[]
    with launch(BINDS,BINDS[0]) as (call,resources):
        boundary=guard(call)
        initial=call("init",seed=int(digest(["wdg12",root])[:15],16))
        for idx in range(0,36,4):
            inds=list(range(idx,idx+4))
            world=episodes(design,101,inds,("warm",))
            x=origins(world)
            actions={"warm":[{"action":i%ACTIONS} for i in inds]}
            observed,_=execute(ev,world,x,actions,idx,"warm",False,call)
            call("update",packets=observed,warm=True)
        for idx in range(0,24,4):
            inds=list(range(idx,idx+4))
            world=episodes(design,202,inds,POLICIES)
            x=origins(world)
            checkpoint=index==0 and idx==12
            if checkpoint:
                boot=call("state")
                ck=save(out/"checkpoint.json",boot)
            proposals=call("proposals",prefixes=x,indices=inds)
            observed,pred=execute(ev,world,x,proposals,idx,"acquisition",False,call)
            fixed=call("update",packets=observed)
            if checkpoint:
                with launch(BINDS,BINDS[0],state=out/"checkpoint.json") as (copy,_):
                    guard(copy)
                    corrupt=rejected(lambda:copy("restore",stamp="f"*64),"checkpoint hash mismatch")
                    check(copy("restore",stamp=ck["sha256"])==digest(boot),"loaded state mismatch")
                    check(copy("proposals",prefixes=x,indices=inds)==proposals,"candidate policy order or RNG")
                    inp={a:[{k:r[k] for k in ("seq","probe")} for r in v] for a,v in observed.items()}
                    check(copy("predict_all",rows=inp,full=False)==pred,"terminal predictions or actions")
                    check(copy("update",packets=observed)==fixed and copy("state")==call("state"),"next update mismatch")
                restore={"receipt":ck,"corrupt_hash_rejected":corrupt,"rng_and_proposals_equal":True,
                         "terminal_predictions_actions_equal":True,"next_state_equal":True}
            history.append({"batch":idx//4,"updates":fixed,
                            "choices":{p:[t["action"] for t in v] for p,v in proposals.items()},
                            "terminal_wins":{p:sum(r["won"] for r in v) for p,v in observed.items()}})
        main,main_detail=evaluate(call,ev,design,"exchange",EXCHANGE)
        deployment,dep_detail=evaluate(call,ev,design,"deployment",DEPLOY)
        final=call("state")
        # Keep fitted weights and running states from frozen evidence, together with the full learner state.
        storage=save(out/"state.json",final)
    check(monotonic()-wall<=85 and resources["rss"]<=256*1024 and storage["bytes"]<1024**2,"development ceiling")
    return {"root":root,"index":index,"status":"COMPLETED","design":asdict(design),"initial":initial,
            "history":history,"witness":obs,"exchange":main,"exchange_detail":main_detail,
            "deployment":deployment,"deployment_detail":dep_detail,"state":storage,"restore":restore,
            "resources":resources|{"evaluator_cpu":process_time()-cpu,"wall":monotonic()-wall},"boundary":boundary,
            "bad_receipt_rejected":ev.probes["bad_receipt_rejected"],"journal":ev.registry.history()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--family",choices=FAMILIES)
    p.add_argument("--output",type=Path)
    p.add_argument("--recover-from",type=Path)
    a=p.parse_args()
    stamp=freeze()
    if a.freeze:
        print(encode(stamp).decode())
        return
    check(stamp==read(HERE/"frozen.json"),"frozen source mismatch")
    a.output.mkdir(parents=True,exist_ok=False)
    for i,r in enumerate(stamp["roots"]):
        if spec(r,i).family!=a.family:
            continue
        if a.recover_from:
            old=a.recover_from/str(r)/"result.json"
            if old.exists() and read(old)["status"]=="COMPLETED":
                continue
        folder=a.output/str(r)
        folder.mkdir()
        try:
            d=trial(r,i,folder,digest(stamp))
        except Exception as fault:
            d={"root":r,"index":i,"status":"TECHNICAL_FAILURE","error":type(fault).__name__+": "+str(fault)}
        save(folder/"result.json",d)
        print(r,d["status"],d.get("error",""),flush=True)


if __name__=="__main__":
    main()
