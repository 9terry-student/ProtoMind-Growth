"""Role-blind H007 intervention and resumption using the existing WDG ledger."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory,TemporaryFile
from time import monotonic

import numpy as np
from wdg01a.common import check,digest,encode
from wdg01b.session import Session,command
from wdg_c2.run_successor import Evaluation,extract,git,rejected
from wdg_c4.runtime import ROOT,RUNTIME,SCIPY,validate_export
from wdg_c4.h007.runner import NATIVE,WORLD

HERE=Path(__file__).resolve().parent
NATIVE=[*NATIVE,"p18_wdg02_h007/rivals.py"]
ARMS=("GROWTH_FULL","GROWTH_BLOCK","FIXED_CAPACITY_MATCH","NONINTEGRATING","FRESH_CORE","PRETRAINED_NEURAL")

def read(path):
    return json.loads(path.read_bytes())

def freeze(phase):
    config=read(HERE/("diagnostic.json" if phase=="diagnostic" else "design.json"))
    local=["worker.py","run.py","diagnostic.json","DIAGNOSTIC_PREREG_KO.md"]
    if phase=="main":
        local+=["design.json","PREREGISTRATION_KO.md"]
    def h(b):return sha256(b).hexdigest()
    return {"phase":phase,"source":config["source"],"code":{x:h((HERE/x).read_bytes()) for x in local},
            "native":{x:h(git("show",config["source"]+":"+x)) for x in NATIVE+WORLD},
            "dependents":{x:h((ROOT/x).read_bytes()) for x in
                          ("wdg_c4/frozen.json","wdg_c4/runtime.py","wdg_c4/h007/runner.py",
                           "wdg_c2/run_successor.py","wdg_multicore/isolation.py","wdg01b/session.py")},
            "runtime":{"python":h(Path(sys.executable).resolve().read_bytes()),
                       "bwrap":h(Path("/usr/bin/bwrap").read_bytes()),
                       "prior_frozen_runtime":read(ROOT/"wdg_c4/frozen.json")["runtime"]}}

@contextmanager
def learner(payload,prior,out,previous=None):
    out.mkdir()
    mounts={payload:"/payload",prior:"/prior",RUNTIME:"/runtime",SCIPY:"/deps"}
    for n in ("wdg01a/common.py","wdg_multicore/__init__.py","wdg_multicore/contract.py",
              "wdg_multicore/isolation.py","wdg_c5/worker.py"):
        mounts[ROOT/n]="/repo/"+n
    if previous is not None: mounts[previous]="/incoming/state.bin"
    args=command(mounts)[:-3]+["--bind",str(out.resolve()),"/export","--setenv","USER","wdg",
        "--setenv","HOME","/tmp","--setenv","OMP_NUM_THREADS","1","--setenv","OPENBLAS_NUM_THREADS","1",
        "/runtime/portable/bin/python3.13","-IBu","/repo/wdg_c5/worker.py"]
    with TemporaryFile() as log, subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as p:
        session=Session(p,log)
        cost={}
        def w(operation,**fields):
            data=session.call({"operation":operation,**fields})
            if "error" in data:raise RuntimeError(data["error"])
            cost.update(cpu=data["cpu"],rss=data["rss"])
            return data["result"]
        try:
            yield w,cost
        finally:
            p.stdin.close()
            try:p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

def make_eval(folder,root,code):
    ev=Evaluation("p18",code,root,folder)
    ev.evaluator_sha=code
    return ev

def boundary(w):
    b=w("boundary")
    check(b["mount"]!=os.readlink("/proc/self/ns/mnt"),"same mount namespace")
    b["forbidden_ingress_rejected"]=rejected(lambda:w("forecast",xs=[{"secret_family":1}]),"InformationLeakageError")
    return b

def observe(ev,w,state,world,t,source=False):
    raw=world.menus[t]
    visible=world.encode(raw).tolist()
    q=None if source else w("question",xs=visible)
    i,a=(t%len(visible),t%3) if q is None else q["choice"]
    req=ev.lock(state,{"menu":visible,"selected":[i,a],"question":q,
        "selection_origin":"EXTERNAL_RESEARCH_AGENT" if source else "PROTOMIND_CORE_GENERATED"})
    def outcome():
        y=world.mean(raw[i],step=t)[a]+world.noise[t,i,int(world.actions[a])]
        nxt=world.encode(world.step_dynamics(raw[i],a,y))
        return {"outcome":y.tolist(),"next_observation":nxt.tolist()}
    r=ev.release(req,outcome)
    return {"row":[visible[i],a,r["outcome"]],"next_x":r["next_observation"],"question":q}

def score(ev,w,state,world,points,t,phase=None):
    xs=world.encode(points).tolist()
    forecasts=w("forecast",xs=xs) if phase is None else {"archive":w("archives",phase=phase,xs=xs)}
    request=ev.lock(state,{"input":xs,"forecasts":forecasts,"sample_checkpoint":t})
    truth=ev.release(request,lambda:world.mean(points,step=t).tolist())
    y=np.asarray(truth)
    return {arm:{"mse":float(np.mean((np.asarray(p)-y)**2)),
                 "channel_mse":np.mean((np.asarray(p)-y)**2,axis=(0,1)).tolist()}
            for arm,p in forecasts.items()}

def goals(ev,w,state,world,arms):
    # Greedy choice is common across all arms. Hidden family is never sent to the learner.
    out={}
    for arm in arms:
        cases=[]
        for i,raw in enumerate(world.goals):
            optimal=world.goal_oracle(i)
            total=0.
            trace=[]
            x=raw.copy()
            for t in range(world.cfg["goal_horizon"]):
                visible=world.encode(x).tolist()
                p=w("forecast",xs=[visible])[arm][0]
                rewards=[world.goal_reward(row,i) for row in p]
                action=int(np.argmax(rewards))
                req=ev.lock(state,{"observation":visible,"choice":action,"forecast":p,
                                  "public_objective":"common_greedy_goal_comparison","objective_index":i})
                result=ev.release(req,lambda:[z.tolist() if hasattr(z,"tolist") else z
                                              for z in world.potential_goal(i,t,x,action)])
                y,nxt,rew=result
                total+=rew
                trace.append({"observation":visible,"action":action,"reward":rew})
                x=np.asarray(nxt)
                if total>=.85:break
            cases.append({"id":i,"success":total>=.85,"return":total,"regret":max(0.,optimal-total),"trace":trace})
        out[arm]={"goals":cases,"success":sum(x["success"] for x in cases),
                  "regret":float(np.mean([x["regret"] for x in cases])),
                  "actions":sum(len(x["trace"]) for x in cases)}
    return out

def cold(folder,payload,prior,seed,family,cfg,code,diagnostic):
    from p18_wdg02_h007.world import World
    began=monotonic()
    wds={x:World(seed,family,x,cfg["budget"]) for x in "ABC"}
    arms=ARMS[:2] if diagnostic else ARMS
    e=make_eval(folder,[seed,family,"cold"],code)
    with learner(payload,prior,folder/"state") as (w,cost):
        b=boundary(w)
        state=w("init",seed=seed+431,arms=arms)
        initial=state
        traces={}; before={}
        for phase in "AB":
            env=wds[phase]
            rows=[observe(e,w,state,env,t,source=True)["row"] for t in range(env.n_steps)]
            for arm in arms:
                if arm!="FRESH_CORE":w("source",phase=phase,arm=arm,rows=rows)
            state=w("state")
            traces[phase]={"observations":rows,"state":state}
            before[phase]=score(e,w,state,env,env.holdout,env.n_steps,phase)
        state=w("begin")
        env=wds["C"]
        measurements={}
        records=[]
        for i in range(env.n_steps+1):
            if i in cfg["stages"]:
                measurements[str(i)]=score(e,w,state,env,env.holdout,i)
            if i==env.n_steps:break
            row=observe(e,w,state,env,i)
            state=w("observe",row=row["row"],next_x=row["next_x"])
            records.append({**row,"state":state})
        history={k:v["history_sha256"] for k,v in state["models"].items()}
        actuals={} if diagnostic else goals(e,w,state,env,cfg["goal_arms"])
        ret={k:score(e,w,state,wds[k],wds[k].holdout,wds[k].n_steps,k) for k in "AB"}
        check(w("state")==state,"outcome collection changed state")
        saved=w("export",name="final")
        validate_export(folder/"state/final.pkl",saved)
        if not diagnostic:check(monotonic()-began<=cfg["wall_seconds"] and cost["rss"]<=cfg["rss_kib"],"resource cap")
    return {"status":"COMPLETED","root":seed,"family":family,"initial":initial,"source":traces,
            "before":before,"target":records,"final":state,"history":history,"stages":measurements,
            "retention":ret,"goals":actuals,"checkpoint":saved,"boundary":b,"resources":cost,
            "journal":e.registry.history(),"wall_seconds":monotonic()-began}

def continued(folder,payload,prior,cfg,code):
    from p18_wdg02_h007.world import World
    import gzip
    cut=cfg["continuation"]
    old_root=cut["root"]
    old_p=ROOT/cut["archived_state"]
    raw=gzip.decompress(old_p.read_bytes())
    check(sha256(raw).hexdigest()==cut["raw_sha256"],"c4 checkpoint hash mismatch")
    blob=folder/"retained.pkl"
    with blob.open("xb") as f:f.write(raw)
    historical=read(ROOT/"wdg_c4/h007/plan.json")
    past=World(old_root,"W5_B","C",historical["budget"])
    old_evidence=json.loads(gzip.decompress((ROOT/"wdg_c4/evidence/h007_primary.json.gz").read_bytes()))[str(old_root)]
    locked=[e["payload"]["lock"]["prediction"]["predictions"] for e in old_evidence["journal"]
            if e["kind"]=="LOCK"][-1]
    shifted=deepcopy(past)
    shifted.phys.family="W5_E"
    shifted.phys.shift_mode="shared_factor_shift"
    shifted.phys.shift_step=0
    rng=np.random.default_rng(cut["new_seed"])
    stimuli=rng.uniform(-.95,.95,(cut["observations"],3))
    holdout=rng.uniform(-.95,.95,(64,3))
    downstream=deepcopy(shifted)
    from p18_wdg01_h006.world import continuous_orthogonal_map
    downstream.q=continuous_orthogonal_map(rng,reference_q=shifted.q,min_dist=.65)
    out={}
    for label in ("unchanged","counterexample"):
        place=folder/label;place.mkdir()
        e=make_eval(place,[old_root,cut["new_seed"],label],code)
        with learner(payload,prior,place/"state",previous=blob) as (w,cost):
            b=boundary(w)
            check(rejected(lambda:w("restore",sha="0"*64),"checkpoint SHA mismatch"),"accept invalid export")
            state=w("restore",sha=cut["raw_sha256"])
            initial=state
            f0=w("forecast",xs=locked["input"])
            check(all(f0[arm]==v for arm,v in locked["predictions"].items()),"v4 reference forecast mismatch")
            probe=w("question",xs=past.encode(stimuli[:4]).tolist())
            initial_choice=probe["choice"]
            before={k:score(e,w,state,env,holdout,0) for k,env in
                    (("legacy",past),("changed",shifted),("new_sensor",downstream))}
            trail=[]
            for i,x in enumerate(stimuli):
                env=shifted if label=="counterexample" and i>=cut["consistent_prefix"] else past
                action=i%3
                visible=env.encode(x).tolist()
                p=w("forecast",xs=[visible])
                request=e.lock(state,{"input":visible,"action":action,"forecasts":p,"exposure_origin":"EXTERNAL_PAIRED"})
                def factual():
                    y=env.mean(x,step=i)[action]
                    return {"result":y.tolist(),"next_observation":env.encode(env.step_dynamics(x,action,y)).tolist()}
                answer=e.release(request,factual)
                row=[visible,action,answer["result"]]
                state=w("observe",row=row,next_x=answer["next_observation"])
                trail.append({"row":row,"state":state,"native_error_squared":
                    ((np.asarray(p["GROWTH_FULL"])[0,action]-answer["result"])**2).tolist()})
            after={k:score(e,w,state,env,holdout,0) for k,env in
                    (("legacy",past),("changed",shifted),("new_sensor",downstream))}
            saved=w("export",name="final")
            validate_export(place/"state/final.pkl",saved)
        out[label]={"initial":initial,"choice":initial_choice,"before":before,"updates":trail,"after":after,
                    "state":state,"checkpoint":saved,"resources":cost,"journal":e.registry.history(),"boundary":b}
    base,revision=out["unchanged"],out["counterexample"]
    n=cut["consistent_prefix"]
    check(base["initial"]==revision["initial"] and base["choice"]==revision["choice"] and
          base["updates"][:n]==revision["updates"][:n],"restored next updates differ")
    return {"status":"COMPLETED","source_root":old_root,"new_seed":cut["new_seed"],
            "restore_sealed_forecasts":True,"equal_next_updates":n,"branches":out,
            "transfer_sensor_distance":float(np.linalg.norm(downstream.q-past.q))}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=("diagnostic","main","continuation"),required=True)
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    kind="diagnostic" if a.phase=="diagnostic" else "main"
    stamp=freeze(kind)
    if a.freeze:
        print(json.dumps(stamp,indent=2));return
    check(stamp==read(HERE/f"frozen_{kind}.json"),"pre-registered source drift")
    cfg=read(HERE/("diagnostic.json" if kind=="diagnostic" else "design.json"))
    a.output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as d:
        d=Path(d);n,v=d/"native",d/"private_eval"
        extract(cfg["source"],NATIVE,n)
        extract(cfg["source"],WORLD,v)
        sys.path.insert(0,str(v))
        prior=d/"bounds.json"
        prior.write_bytes(encode(read(v/WORLD[-1])["growth_bounds"]))
        if a.phase=="continuation":
            options=[(cfg["continuation"]["new_seed"],None)]
        elif kind=="diagnostic":
            options=[(cfg["root"],cfg["family"])]
        else:
            options=[(r["root"],r["family"]) for r in cfg["roots"]]
        for root,family in options:
            work=a.output/str(root);work.mkdir()
            try:
                r=continued(work,n,prior,cfg,digest(stamp)) if family is None else cold(
                    work,n,prior,root,family,cfg,digest(stamp),kind=="diagnostic")
            except Exception as exc:
                r={"root":root,"family":family,"status":"TECHNICAL_FAILURE","type":type(exc).__name__,"error":str(exc)}
            (work/"result.json").write_bytes(encode(r)+b"\n")
            print(root,r["status"],r.get("error",""),flush=True)

if __name__=="__main__":
    main()
