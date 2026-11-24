"""Native H006 partial sharing and counterexample exposure, using prior sealed evaluators."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation,extract,rejected
from wdg_c3.run_p18 import domains,goals,measure,probe,align
from .runtime import launch,validate_export


def enter(w,seed,cfg):
    w("init",seed=seed,recipe=cfg["weights"])
    b=w("boundary")
    check(b["mount"]!=os.readlink("/proc/self/ns/mnt"),"shared learner mount")
    return b


def smoke(folder,cfg,payload,prior):
    xs=[[.1,.2,.3],[-.1,.25,.37]]
    next_row=[xs[0],0,[.1,.21]]
    with launch("p18",folder/"original",payload,prior) as (w,_):
        enter(w,cfg["smoke"],cfg)
        for k in "AB":
            w("source",phase=k,row=next_row)
        w("begin",smoke=True)
        w("observe",row=[xs[1],1,[.11,.42]])
        stamp=w("export",name="state")
        path=folder/"original/state.pkl"
        validate_export(path,stamp)
        p=w("forecast",arm="H006_NATIVE",x=xs)
        q=w("question",xs=xs)
        update=w("observe",row=next_row)
        next_p=w("forecast",arm="H006_NATIVE",x=xs)
    with launch("p18",folder/"restored",payload,prior,restore=path) as (w,_):
        enter(w,cfg["smoke"],cfg)
        refusal=rejected(lambda:w("restore",sha="0"*64),"checkpoint SHA mismatch")
        check(w("restore",sha=stamp["sha256"])==stamp["state"],"restored state differs")
        check(w("forecast",arm="H006_NATIVE",x=xs)==p,"restored prediction differs")
        check(w("question",xs=xs)==q,"restored choice or RNG differs")
        check(w("observe",row=next_row)==update,"subsequent update differs")
        check(w("forecast",arm="H006_NATIVE",x=xs)==next_p,"subsequent prediction differs")
    return {"status":"VERIFIED","mode":"ADAPTER_FULL_STATE_RESTORE","checkpoint":stamp,
            "cross_process":True,"prediction_action_and_next_update":True,"tamper_rejected":refusal}


def prepare_archive(w,e,a,b,cfg):
    trace={}
    state={"revision":0}
    for phase,world in (("A",a),("B",b)):
        trace[phase]=[]
        for t,menu in enumerate(world.menus):
            xs=world.encode(menu).tolist()
            i,act=t%len(xs),t%3
            req=e.lock(state,{"visible_menu":xs,"chosen_action":[i,act],"choice_origin":"EXTERNAL_RESEARCH_AGENT"})
            y=e.release(req,lambda:probe(world,t,i,act))
            row=[xs[i],act,y]
            state=w("source",phase=phase,row=row)
            trace[phase].append({"row":row,"state":state})
    bridge=w("integrate",validation=cfg["validation_B"])
    before={}
    for k,world in (("A",a),("B",b)):
        before[k]=measure(e,{"state":state,"pred":w("archive",phase=k,x=world.encode(world.holdout).tolist())},
                          world.holdout,world,len(world.menus))
    return {"trace":trace,"bridge":bridge,"before":before,"journal":e.registry.history()}


def branch(folder,world,original_a,original_b,name,w,arms,stamp,root,cfg):
    e=Evaluation("p18",stamp,[root,name],folder)
    e.evaluator_sha=stamp
    state=w("begin")
    samples=[]
    checkpoints={}
    monitor=name.startswith("W4_")
    public=world.encode(world.holdout).tolist()
    def cut(n):
        p={"state":state,"pred":{k:w("forecast",arm=k,x=public)["pred"] for k in arms}}
        point=measure(e,p,world.holdout,world,n)
        checkpoints[str(n)]={"metrics":point,"routing":w("detail")["routing"]}
    cut(0)
    for t,menu in enumerate(world.menus):
        xs=world.encode(menu).tolist()
        q=w("question",xs=xs)
        given=t<3
        i,act=(0,world.actions.tolist().index(int(original_a.actions[t%3]))) if given else q["selection"]
        request=e.lock(state,{"visible_menu":xs,"question":q,"choice":[i,act],
                               "choice_origin":"EXTERNAL_RESEARCH_AGENT" if given else "PROTOMIND_CORE_GENERATED"})
        y=e.release(request,lambda:probe(world,t,i,act))
        row=[xs[i],act,y]
        state=w("observe",row=row,monitor=monitor)
        samples.append({"row":row,"choice_trace":q,"state":state,"exposure_origin":"external" if given else "native"})
        if t+1 in (12,24):
            cut(t+1)
    final=w("detail")
    check(len(set(final["per_arm_history"].values()))==1,"arms had different new observations")
    ret={}
    for k,v in (("A",original_a),("B",original_b)):
        ret[k]=measure(e,{"state":state,"pred":w("archive",phase=k,x=v.encode(v.holdout).tolist())},
                       v.holdout,v,len(v.menus))
    real={}
    for arm in arms:
        d=folder/arm
        d.mkdir()
        ge=Evaluation("p18",stamp,[root,name,arm,"goals"],d)
        ge.evaluator_sha=stamp
        real[arm]=goals(ge,world,arm,w)
    check(w("detail")["state"]==final["state"],"probe altered native state")
    return {"stages":checkpoints,"observed":samples,"final":final,"retention":ret,"goals":real,
            "mapping":align(world,original_a,final["map"],name),
            "shift":{"step":world.w4_shift_step,"kind":world.w4_shift_mode} if monitor else None,
            "journal":e.registry.history()}


def experiment(folder,root,cfg,stamp,payload,prior):
    from p18_wdg01_h006.world import World
    start=monotonic()
    cfg={**cfg,"arms":cfg["arms"]}
    a,b,worlds=domains(root,cfg)
    w4=(World(root,"W4_shift","A",cfg["budget"]),World(root,"W4_shift","B",cfg["budget"]))
    worlds["W4_SHIFT"]=World(root,"W4_shift","C",cfg["budget"])
    worlds["W4_CONTROL"]=World(root,"W4_no_shift","C",cfg["budget"])
    rows={}
    archives={}
    for label,pair in (("ordinary",(a,b)),("monitor",w4)):
        parent=folder/label
        parent.mkdir()
        with launch("p18",parent/"models",payload,prior) as (w,cost):
            boundary=enter(w,root+cfg["seed_offset"],cfg)
            test=rejected(lambda:w("forecast",arm="H006_NATIVE",x=[{"secret_world":1}]),"InformationLeakageError")
            e=Evaluation("p18",stamp,[root,label,"source"],parent)
            e.evaluator_sha=stamp
            archives[label]=prepare_archive(w,e,*pair,cfg)
            archives[label]["boundary"]=boundary
            archives[label]["forbidden_ingress_rejected"]=test
            available=[v for v in cfg["views"] if v.startswith("W4_")==(label=="monitor")]
            for index,view in enumerate(available):
                output=parent/view
                output.mkdir()
                result=branch(output,worlds[view],*pair,view,w,cfg["arms"],stamp,root,cfg)
                name=f"state_{index}"
                saved=w("export",name=name)
                validate_export(parent/"models"/(name+".pkl"),saved)
                result["checkpoint"]={"path":f"{label}/models/{name}.pkl",**saved}
                rows[view]=result
                check(monotonic()-start<=cfg["wall_seconds"] and cost["rss"]<=cfg["rss_kib"],"role cap")
            archives[label]["cost"]=dict(cost)
    return {"status":"COMPLETED","root":root,"archives":archives,"views":rows,"wall":monotonic()-start}


def main():
    from .freeze import verified
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    design,stamp=verified()
    cfg=design["p18"]
    a.output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as temp:
        root=Path(temp)
        s,e=root/"payload",root/"world"
        extract(cfg["source"],["p18_wdg01_h006/core.py","p18_wdg01_h006/neural.py","p18_open_concept_h004/wire.py"],s)
        extract(cfg["source"],["p18_wdg01_h006/world.py","p18_wdg01_h006/H006_PROTOCOL.json"],e)
        sys.path.insert(0,str(e))
        prior=root/"public.json"
        prior.write_bytes(encode({"bounds":json.loads((e/"p18_wdg01_h006/H006_PROTOCOL.json").read_bytes())["bounds"]}))
        if a.smoke:
            x=smoke(a.output,cfg,s,prior)
            (a.output/"smoke.json").write_bytes(encode(x))
            print(x["status"])
            return
        for seed in cfg["roots"]:
            child=a.output/str(seed)
            child.mkdir()
            try:
                x=experiment(child,seed,cfg,digest(stamp),s,prior)
            except Exception as exc:
                x={"status":"TECHNICAL_FAILURE","type":type(exc).__name__,"error":str(exc),"root":seed}
            (child/"result.json").write_bytes(encode(x))
            print(seed,x["status"],x.get("error",""),flush=True)


if __name__=="__main__":
    main()
