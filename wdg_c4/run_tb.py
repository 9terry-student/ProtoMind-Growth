"""Evaluate relation range and compare gate behavior through real native paths."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation,rejected
from .runtime import ROOT,launch,validate_export
from .tb_scope import Physics

sys.path.insert(0,str(ROOT/"wdg_multicore/vendor/track_b_v1010_eval"))


def public(task):
    return {k:task[k] for k in ("start_obs","axis","goal","horizon")}


def native(worker,cfg,strong=False):
    worker("init",track="tb",arm="STRONG_GENERAL_LEARNER" if strong else "SAME_CORE_REUSE",seed=cfg["seed"])
    b=worker("boundary")
    check(b["mount_ns"]!=os.readlink("/proc/self/ns/mnt") and
          all(b[k] for k in ("python_isolated","vault_denied","readonly","proc_vault_absent","env_key_absent"))
          and not b["af_inet_routes"],"learning boundary")
    return b


def smoke(folder,cfg):
    world=Physics(cfg["smoke"])
    challenge={"tasks":[{"start_obs":[0.1,0.2,0.3,0.4,0.1,0.],"axis":1,"goal":.1,"horizon":2}],"cases":[]}
    rows=[world.episode(cfg["smoke"]+i*17,"SUSTAINED",cfg["steps"],i) for i in range(5)]
    with launch("tb",folder/"original") as (w,_):
        native(w,cfg)
        for row in rows[:4]:
            w("observe",payload=row)
        stamp=w("export",name="before")
        point=folder/"original/before.pt"
        validate_export(point,stamp)
        start=w("measures",public=challenge)
        w("observe",payload=rows[4])
        control=w("measures",public=challenge)
    with launch("tb",folder/"restored",restore=point) as (w,_):
        native(w,cfg)
        refusal=rejected(lambda:w("restore",sha="0"*64,external=True),"checkpoint SHA mismatch")
        check(w("restore",sha=stamp["sha256"],external=True)==stamp["state"],"state differs")
        check(w("measures",public=challenge)==start,"restored forecast or action differs")
        w("observe",payload=rows[4])
        check(w("measures",public=challenge)==control,"restored subsequent learning differs")
    return {"status":"VERIFIED","mode":"ADAPTER_FULL_STATE_RESTORE","checkpoint":stamp,
            "cross_process":True,"prediction_action_and_next_update":True,"tamper_rejected":refusal}


def release_training(e, roles, row):
    x={"state":row["start_obs"],"action":row["actions"][0],"prev":-1}
    forecasts={k:v("one_step",x=x["state"],action=x["action"],prev=-1) for k,v in roles.items()}
    state=forecasts["native"]["state"]
    # Only the public first action is known before the next observations.
    request=e.lock({"revision":state["knowledge_revision"],"state":state},forecasts)
    observed=e.release(request,lambda:row)
    return {k:v("observe",payload=observed) for k,v in roles.items()}


def experiment(folder,root,cfg,stamp):
    clock=monotonic()
    world=Physics(root)
    source_rows=[]
    e=Evaluation("tb",stamp,[root,"training"],folder)
    extras={}
    with ExitStack() as stack:
        roles={}; costs={}; boundaries={}
        for name in ("native","fresh","strong"):
            roles[name],costs[name]=stack.enter_context(launch("tb",folder/name))
            boundaries[name]=native(roles[name],cfg,name=="strong")
        n=roles["native"]
        learners={k:roles[k] for k in ("native","strong")}
        test=rejected(lambda:n("one_step",x=[{"secret_world":1}],action=0,prev=-1),"InformationLeakageError")
        for i in range(cfg["sources"]):
            row=world.episode(root+1100+i*17,"SUSTAINED" if i<16 else "OVERLAP",cfg["steps"],i)
            source_rows.append({"row":row,"revisions":release_training(e,learners,row)})
        bases={k:w("export",name="base") for k,w in learners.items()}
        for k in bases:
            validate_export(folder/k/"base.pt",bases[k])
        for branch_index,name in enumerate(cfg["branches"]):
            world_folder=folder/("world_"+name)
            world_folder.mkdir()
            t=Evaluation("tb",stamp,[root,name],world_folder)
            targets,probes,seq,alias=world.targets(name,cfg)
            pub={"tasks":[public(x) for x in targets],"cases":[]}
            for k,w in learners.items():
                check(w("restore",sha=bases[k]["sha256"])==bases[k]["state"],"failed to branch from base")
            initial=n("stamp")
            before={k:w("measures",public=pub) for k,w in roles.items()}
            before_req=t.lock({"revision":initial["state"]["knowledge_revision"]},before)
            def score(group):
                ret={}
                indices={tuple(s):i for i,s in enumerate(seq)}
                for arm,data in group.items():
                    marks=[]
                    for target,result in zip(targets,data["prediction"]["plans"],strict=True):
                        y=np.asarray(target["physical"])[:,target["axis"]]
                        errs=np.abs(y-target["goal"])
                        ranking=result["rank"]
                        idx=indices[tuple(result["plan"])]
                        err=float(errs[idx])
                        marks.append({"error":err,"success":err<=cfg["goal_tolerance"],"regret":max(0.,err-float(min(errs))),
                                      "first_action":result["first"],"top5_actual_error":float(np.mean(errs[ranking[:5]])),
                                      "qualified":target["qualified"]})
                    ret[arm]=marks
                return ret
            past=t.release(before_req,lambda:score(before))
            rows=[]
            for i in range(cfg["exposures"]):
                row=world.episode(root+3000+i*17,name,cfg["steps"],i+cfg["sources"])
                rows.append({"row":row,"revisions":release_training(t,learners,row)})
            current=n("stamp")
            forecasts={k:w("measures",public=pub) for k,w in roles.items()}
            for arm in ("relations","slot_gates","slot:-1",*(f"slot:{s}" for s in current["slots"])):
                forecasts[arm]=n("measures",public=pub,component=arm)
            check(forecasts["slot:-1"]==forecasts["native"],"sham changed model")
            test_probes=[]
            for x in probes:
                a=n("one_step",**x["fields"])
                b=n("one_step",bypass=True,**x["fields"])
                test_probes.append({"native":a["pred"],"gate_bypassed":b["pred"]})
            req=t.lock({"revision":current["state"]["knowledge_revision"]},
                       {"plans":forecasts,"one_step":test_probes})
            score_result=t.release(req,lambda:{"goals":score(forecasts),"physical_probe":[r["next"] for r in probes]})
            cut_name=f"state_{branch_index}"
            exports={k:w("export",name=cut_name) for k,w in learners.items()}
            for k in exports:
                validate_export(folder/k/(cut_name+".pt"),exports[k])
                exports[k]["path"]=f"{k}/{cut_name}.pt"
            extras[name]={"before":past,"after":score_result,"initial":initial,"final":current,"rows":rows,
                          "slot_needed":int(world.spec.slot_old),"probes":probes,"test_probes":test_probes,
                          "targets":targets,"alias":alias,"gates_changed_plan":forecasts["slot_gates"]!=forecasts["native"],
                          "artifacts":exports,"journal":t.registry.history()}
            check(monotonic()-clock<=cfg["wall_seconds"] and all(c["rss"]<=cfg["rss_kib"] for c in costs.values()),
                  "role resource cap")
        return {"status":"COMPLETED","root":root,"branches":extras,"source":source_rows,"base":bases,
                "boundaries":boundaries,"ingress_probe":test,"journal":e.registry.history(),"cost":costs}


def main():
    from .freeze import verified
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--recover-root",type=int)
    a=p.parse_args()
    design,stamp=verified()
    cfg=design["tb"]
    a.output.mkdir(parents=True,exist_ok=False)
    if a.smoke:
        x=smoke(a.output,cfg)
        (a.output/"smoke.json").write_bytes(encode(x))
        print(x["status"])
        return
    if a.recover_root is not None:
        check(a.recover_root in cfg["roots"],"unregistered recovery root")
    for root in cfg["roots"] if a.recover_root is None else [a.recover_root]:
        child=a.output/str(root)
        child.mkdir()
        try:
            x=experiment(child,root,cfg,digest(stamp))
        except Exception as exc:
            x={"status":"TECHNICAL_FAILURE","type":type(exc).__name__,"error":str(exc),"root":root}
        (child/"result.json").write_bytes(encode(x))
        print(root,x["status"],x.get("error",""),flush=True)


if __name__=="__main__":
    main()
