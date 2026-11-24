"""H006 same-history causal comparison with an evaluator that holds all world truth."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import json
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic, process_time

import numpy as np
from wdg01a.common import check, digest, encode
from wdg01b.session import Session, command
from wdg_c2.run_successor import Evaluation, extract, rejected
from wdg_c3.freeze import verified

ROOT = Path(__file__).resolve().parents[1]
RUNTIME=Path(sys.prefix).parent
SCIPY=Path.home()/".local/state/wdg-c2-deps"


@contextmanager
def launch(sources, prior):
    includes=("wdg01a/common.py","wdg_multicore/__init__.py","wdg_multicore/contract.py",
              "wdg_multicore/isolation.py","wdg_c3/p18_worker.py")
    binds={RUNTIME:"/runtime",SCIPY:"/deps",sources:"/payload",prior:"/config/learner_prior.json"}
    binds.update({ROOT/x:"/code/"+x for x in includes})
    args=command(binds)[:-3]+["--setenv","OPENBLAS_NUM_THREADS","1","--setenv","OMP_NUM_THREADS","1",
        "--setenv","USER","wdg","--setenv","LOGNAME","wdg","--setenv","HOME","/tmp",
                              "/runtime/portable/bin/python3.13","-IBu","/code/wdg_c3/p18_worker.py"]
    with TemporaryFile() as err, subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err) as child:
        session=Session(child,err)
        cost={}
        def call(op,**fields):
            x=session.call({"operation":op,**fields})
            if "error" in x:
                raise RuntimeError(x["error"])
            cost.update(cpu_seconds=x["cpu"],peak_rss_kib=x["rss"])
            return x["result"]
        try:
            yield call,cost
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def domains(root,cfg):
    from p18_wdg01_h006.world import World, Mechanism
    c=cfg["budget"]
    a=World(root,"W1b","A",c)
    b=World(root,"W1b","B",c)
    rotated=World(root,"W1b","C",c)
    views={}
    for view in ("NATIVE","SENSOR_ONLY","ACTION_ONLY","SENSOR_AND_ACTION","PARTIAL"):
        x=deepcopy(rotated)
        if view not in ("SENSOR_ONLY","SENSOR_AND_ACTION"):
            x.q=a.q.copy()
        if view in ("ACTION_ONLY","SENSOR_AND_ACTION"):
            x.actions=np.roll(a.actions,1)
        if view=="PARTIAL":
            class Partial:
                def __init__(self, left, right):
                    self.left,self.right=left,right
                def response(self,z):
                    out=self.left.response(z).copy()
                    out[...,1]=self.right.response(z)[...,1]
                    return out
            x.mech=Partial(x.mech,Mechanism(root+30271,alt_family=True))
        views[view]=x
    views["NO_SHARE"]=World(root,"W2","C",c)
    views["ALIASED"]=World(root,"W1c_unrec","C",c)
    return a,b,views


def measure(ev, forecasts, raw, world, step):
    public=world.encode(raw).tolist()
    request=ev.lock(forecasts["state"],{"input":public,"predictions":forecasts["pred"]})
    truth=ev.release(request,lambda:world.mean(raw,step).tolist())
    y=np.asarray(truth)
    return {arm:{"mse":float(np.mean((np.asarray(points)-y)**2)),
                 "channel_mse":np.mean((np.asarray(points)-y)**2,axis=(0,1)).tolist()}
            for arm,points in forecasts["pred"].items()}


def probe(world,t,i,a):
    z=world.menus[t,i]
    return (world.mean(z,t)[a]+world.noise[t,i,int(world.actions[a])]).tolist()


def goals(ev, world, arm, call):
    records=[]
    for g,z0 in enumerate(world.goals):
        z,total=z0,0.
        ch=g%2
        used=[]
        for step in range(world.cfg["goal_horizon"]):
            x=world.encode(z).tolist()
            pred=call("forecast",arm=arm,x=[x])
            action=int(np.argmax(np.asarray(pred["pred"])[0,:,ch]))
            request=ev.lock(pred["state"],{"obs":x,"actions":pred["pred"],"selected":action,
                                           "goal":g,"channel":ch,"step":step})
            answer=ev.release(request,lambda:[r.tolist() for r in world.potential_goal(g,step,z,action)])
            total += answer[0][ch]
            z=np.asarray(answer[1])
            used.append({"features":x,"choice":action,"gain":answer[0][ch]})
            if total>=.82:
                break
        best=world.goal_oracle(g,ch)
        records.append({"goal":g,"return":total,"success":total>=.82,"regret":max(0.,best-total),
                        "oracle_can_succeed":best>=.82,"actions":used})
    return {"score":sum(r["success"] for r in records),"regret":float(np.mean([r["regret"] for r in records])),
            "actions":sum(len(r["actions"]) for r in records),"records":records,"journal":ev.registry.history()}


def align(world,a, learned, view):
    q=world.true_map_to(a)
    data={"comparison":q,"learned":learned,
          "action_accuracy":float(np.mean(np.asarray(q["actions"])==learned["actions"])),
          "sensor_error_fro":float(np.linalg.norm(np.asarray(q["sensor"])-learned["sensor"])),
          "physical_claim_applicable":view not in {"ALIASED","NO_SHARE","PARTIAL"}}
    if view=="ALIASED":
        lat=np.asarray([[0.1,-.7,.5],[0.1,.7,-.5]])@world.q.T
        enc=world.encode(lat)
        separation=float(np.max(np.abs(np.diff(world.mean(lat),axis=0))))
        check(np.max(np.abs(enc[0]-enc[1]))<1e-12 and separation>1e-6,"invalid alias witness")
        data["same_sensor_distinct_behavior"]=separation
    return data


def trial(root,cfg,stamp,output,sources,prior):
    start,cpu=monotonic(),process_time()
    source_config={**stamp["code"],**stamp["external"]["p18"]}
    script_digest=digest(source_config)
    a,b,views=domains(root,cfg)
    with launch(sources,prior) as (call,cost):
        boundary=call("boundary")
        check(boundary["mount_namespace"]!=str(Path("/proc/self/ns/mnt").readlink()),"same learner/evaluator mounts")
        bad_input=rejected(lambda:call("forecast",arm="H006_NATIVE",x=[{"secret_oracle":1}]),
                           "InformationLeakageError")
        seed=root+cfg["seed_offset"]
        fresh=call("init",seed=seed,recipe=cfg["neural_recipe"])
        state={"revision":0,"initial":fresh["state"]}
        source_trace={}
        folder=output/"source"
        folder.mkdir()
        ev=Evaluation("p18",script_digest,[root,"source"],folder)
        ev.evaluator_sha=script_digest
        for phase,world in (("A",a),("B",b)):
            sampled=[]
            for t,menu in enumerate(world.menus):
                xs=world.encode(menu).tolist()
                i,action=t%len(xs),t%3
                request=ev.lock(state,{"observations":xs,"protocol_action":[i,action]})
                outcome=ev.release(request,lambda:probe(world,t,i,action))
                row=[xs[i],action,outcome]
                state=call("learn_source",phase=phase,row=row)
                sampled.append({"row":row,"state":state})
            source_trace[phase]=sampled
        integration=call("integrate",validation_B=cfg["validation_B"])
        archive0={}
        for phase,world in (("A",a),("B",b)):
            x=world.encode(world.holdout).tolist()
            first=call("archive",phase=phase,x=x)
            archive0[phase]=measure(ev,{"state":state,"pred":first},world.holdout,world,len(world.menus))
        arms=cfg["arms"]
        out={}
        for name in cfg["views"]:
            world=views[name]
            start_state=call("begin")
            f=output/name
            f.mkdir()
            v=Evaluation("p18",script_digest,[root,name],f)
            v.evaluator_sha=script_digest
            x=world.encode(world.holdout).tolist()
            before=measure(v,{"state":start_state,"pred":{k:call("forecast",arm=k,x=x)["pred"] for k in arms}},
                           world.holdout,world,0)
            rows=[]
            state=start_state
            for t,menu in enumerate(world.menus):
                xs=world.encode(menu).tolist()
                q=call("question",xs=xs)
                prescribed=t<cfg["matched_warmup_rows"]
                i,action=(0,world.actions.tolist().index(int(a.actions[t%3]))) if prescribed else q["selection"]
                req=v.lock(state,{"menu":xs,"native_question":q,"actual_choice":[i,action],
                                  "origin":"EXTERNAL_RESEARCH_AGENT" if prescribed else q["origin"]})
                if name=="NATIVE" and t==0:
                    bad_lock=rejected(lambda:v.release(dict(req,world_seal="bad"),lambda:None),"untampered")
                y=v.release(req,lambda:probe(world,t,i,action))
                row=[xs[i],action,y]
                state=call("observe",row=row)
                check(state["revision"]==t+1,"H006 target revision drift")
                rows.append({"row":row,"state":state,"question":q,"externally_prescribed":prescribed})
            h=call("report")
            check(h["matches"],"matched exposure broken")
            after=measure(v,{"state":state,"pred":{k:call("forecast",arm=k,x=x)["pred"] for k in arms}},
                          world.holdout,world,len(rows))
            ret={}
            for phase,origin in (("A",a),("B",b)):
                px=origin.encode(origin.holdout).tolist()
                ret[phase]=measure(v,{"state":state,"pred":call("archive",phase=phase,x=px)},
                                   origin.holdout,origin,len(origin.menus))
            go={}
            for arm in arms:
                sub=f/arm
                sub.mkdir()
                ge=Evaluation("p18",script_digest,[root,name,arm,"goals"],sub)
                ge.evaluator_sha=script_digest
                go[arm]=goals(ge,world,arm,call)
            check(call("report")["state"]==h["state"],"inference changed native state")
            a_delta=ret["A"]["native"]["mse"]-archive0["A"]["native"]["mse"]
            b_gain=after["FRESH_CORE"]["mse"]-after["H006_NATIVE"]["mse"]
            out[name]={"before":before,"after":after,"retention":ret,"learner":h,"update_trace":rows,
                       "actual":go,"alignment":align(world,a,h["map"],name),"journal":v.registry.history(),
                       "gate":[a_delta<=cfg["max_a_delta"],b_gain>=cfg["min_b_gain"],
                               go["H006_NATIVE"]["score"]>=go["FRESH_CORE"]["score"]],
                       "a_delta":a_delta,"b_gain_vs_fresh":b_gain}
            check(monotonic()-start<=cfg["wall_each_seconds"],"H006 wall cap")
            check(cost["peak_rss_kib"]<=cfg["rss_limit_kib"],"H006 RSS cap")
        return {"root":root,"status":"COMPLETED","archive_before":archive0,"integration":integration,
                "source_trace":source_trace,"source_journal":ev.registry.history(),
                "views":out,"learner_cost":cost,"boundary":boundary,"bad_input":bad_input,
                "bad_lock":bad_lock,"cost":{"cpu_seconds":process_time()-cpu,
                "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},"wall":monotonic()-start}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    design,stamp=verified()
    cfg=design["p18"]
    a.output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as temp:
        p=Path(temp)
        s,e=p/"sources",p/"evaluator"
        extract(cfg["core"],["p18_wdg01_h006/core.py","p18_wdg01_h006/neural.py","p18_open_concept_h004/wire.py"],s)
        extract(cfg["core"],["p18_wdg01_h006/world.py",cfg["prior_source"]],e)
        sys.path.insert(0,str(e))
        prior=p/"public.json"
        prior.write_bytes(encode({"bounds":json.loads((e/cfg["prior_source"]).read_bytes())["bounds"]}))
        for root in cfg["roots"]:
            folder=a.output/str(root)
            folder.mkdir()
            try:
                row=trial(root,cfg,stamp,folder,s,prior)
            except Exception as exc:
                row={"root":root,"status":"TECHNICAL_FAILURE","type":type(exc).__name__,"error":str(exc)}
            (folder/"result.json").write_bytes(encode(row)+b"\n")
            print(root,row["status"],row.get("error",""),flush=True)


if __name__=="__main__":
    main()
