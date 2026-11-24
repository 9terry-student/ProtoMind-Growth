"""H005 and WDG-01 share one isolated development execution contract."""
import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import psutil
import torch

from p18_open_concept_h004.wire import digest, file_hash, lock, raw
from .core import Core
from .neural import Neural

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"H005_PROTOCOL.json").read_bytes())
ARCHIVE_NAMES=("A","B")


class Oracle:
    def __enter__(self):
        self.p=subprocess.Popen([sys.executable,"-B","-m","p18_wdg01_h005.evaluator"],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.process=psutil.Process(self.p.pid)
        return self

    def __exit__(self,*err):
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.p.stdout.close()

    def send(self,op,*args,**extra):
        self.p.stdin.write(raw({"op":op,"args":args,**extra})+b"\n")
        self.p.stdin.flush()
        data=self.p.stdout.readline()
        if not data:
            raise RuntimeError(f"evaluator stopped during {op}")
        return json.loads(data)

    def cpu(self):
        t=self.process.cpu_times()
        return t.user+t.system


def checkpoint(core,path,phase,trace,prior=None):
    state=core.export()
    name=f"model_{phase}.json"
    h=lock(path/name,state)
    prev=trace[-1]["sha256"] if trace else prior
    # Runtime identity can distinguish the continued treatment from deliberate clones.
    step={"phase":phase,"logical_instance":core.identity,"runtime_token":core.token,"pid":os.getpid(),
          "sha256":h,"parent_sha256":prev,"file":str((path/name).relative_to(path.parent.parent))
          if path.parent.parent in (path/name).parents else name}
    if isinstance(core,Core):
        step["model_fingerprints"]={k:digest(v.export()) for k,v in core.models.items()}
        step["capsule_fingerprint"]=digest(core.capsule.export()) if core.capsule is not None else None
    trace.append(step)
    return h


def prepare(path):
    path.mkdir(parents=True)
    for name in ("PREDICTION_LOCKS","queries","goals"):
        (path/name).mkdir()


def enter(oracle,path,root,family,phase,source_kind):
    return oracle.send("open",path=str(path.resolve()),seed=root,family=family,stage=phase,
                       config=P["budget"],source_kind=source_kind)["holdout"]


def prediction_lock(oracle,path,phase,n,pred,checkpoint_hash,hashes,core,views):
    payload={"phase":phase,"n":n,"predictions":pred,"model_sha256":checkpoint_hash,
             "local_evidence_sha256":digest(core.rows.get(phase,[])),"source_code_sha256":hashes,
             "scope":"forecast of unobserved numerical intervention responses in current world",
             "views":views,"falsifiers":P["falsifiers"],"provenance":P["prior"]}
    h=lock(path/"PREDICTION_LOCKS"/f"{phase}_{n:03d}.json",payload)
    assert oracle.send("seal",n,h)==h
    return h


def probe(oracle,path,phase,t,menu,selection,preds,core):
    arm={"phase":phase,"step":t,"selected":selection,"menu":menu,"numeric_predictions":preds,
         "history_sha256":digest(core.rows.get(phase,[]))}
    h=lock(path/"queries"/f"{phase}_{t:03d}.json",arm)
    response=oracle.send("act",h)
    assert response["receipt"]==h
    idx,action=selection
    row=[menu[idx],action,response["y"]]
    lock(path/"queries"/f"{phase}_{t:03d}.response.json",{"query_sha256":h,"row":row})
    return row


def run_sources(oracle,path,seed,family,learner_seed,source_kind,hashes):
    prepare(path)
    orig_cpu,ev_cpu,wall=time.process_time(),oracle.cpu(),time.perf_counter()
    process=psutil.Process()
    core=Core(learner_seed,f"{family}-{seed}-{source_kind}-original",P["bounds"])
    trace=[]
    checkpoint(core,path,"cold",trace)
    forecasts,contexts={}, {}
    rng=np.random.default_rng(learner_seed+733)
    for phase in ARCHIVE_NAMES:
        xs=enter(oracle,path,seed,family,phase,source_kind)
        core.enter_source(phase)
        for t in range(P["budget"][phase]):
            menu=oracle.send("menu")
            selection=[int(rng.integers(len(menu))),t%3]
            prior=core.models[phase].predict(menu).tolist()
            row=probe(oracle,path,phase,t,menu,selection,{"local":prior,"policy":"uniform_state_balanced_action"},core)
            core.learn_source(phase,row)
        if phase=="B":
            core.integrate(P["budget"]["validation_B"])
        h=checkpoint(core,path,phase,trace)
        forecasts[phase]=core.models[phase].predict(xs).tolist()
        contexts[phase]=xs
        prediction_lock(oracle,path,phase,P["budget"][phase],{"local":forecasts[phase]},h,hashes,core,
                        {"scope":"standalone archived source knowledge"})
        # Sources are deliberately not graded here. Target decisions never see holdout outcomes.
    out={"trace":trace,"coreside_cpu_seconds":time.process_time()-orig_cpu,
         "evaluator_cpu_seconds":oracle.cpu()-ev_cpu,"wall_seconds":time.perf_counter()-wall,
         "learner_rss_sample":process.memory_info().rss,"oracle_rss_sample":oracle.process.memory_info().rss,
         "samples":P["budget"]["A"]+P["budget"]["B"],
         "candidate_reads":(P["budget"]["A"]+P["budget"]["B"])*P["budget"]["menu"],
         "linear_solves":sum(m.solves for m in core.models.values())+core.capsule.solves-core.models["A"].solves}
    lock(path/"SOURCE_RUN.json",out)
    return core,contexts,forecasts,out


def goal_episode(oracle,path,core,view,index,proposal_hash,blocked):
    xmeta=oracle.send("goal_start",view,index)
    x,total,steps=xmeta["x"],0.0,0
    for t in range(xmeta["horizon"]):
        result=core.predict([x],blocked=blocked)[0]
        a=int(np.argmax(result[:,xmeta["channel"]]))
        payload={"goal":index,"stage_step":t,"channel":xmeta["channel"],"target":xmeta["target"],
                 "x":x,"remaining":xmeta["target"]-total,"predictions":result.tolist(),
                 "action":a,"replanning":"observe new state and rerank every step","C_final_sha256":proposal_hash}
        h=lock(path/"goals"/f"{view}_{index:02d}_{t:02d}.json",payload)
        answer=oracle.send("goal_act",h)
        assert answer["action_receipt"]==h
        total+=answer["gain"]
        steps+=1
        lock(path/"goals"/f"{view}_{index:02d}_{t:02d}.response.json",answer)
        if answer["done"]:
            return steps
        x=answer["x"]
    raise RuntimeError("goal did not terminate at horizon")


def target(oracle,path,core,seed,family,treatment,source_kind,hashes,learner_seed,
           source=None,source_contexts=None,source_predictions=None,matched=None,do_goals=True,initial_trace=None):
    prepare(path)
    clocks=(time.process_time(),oracle.cpu(),time.perf_counter())
    proc=psutil.Process()
    peak=[proc.memory_info().rss,oracle.process.memory_info().rss]
    if isinstance(core,Core):
        core.start_target(treatment)
    core_id=id(core)
    trace=list(initial_trace or [])
    if not trace:
        checkpoint(core,path,"C_entry_fork" if source else "cold",trace,source["trace"][-1]["sha256"] if source else None)
    xs=enter(oracle,path,seed,family,"C",source_kind)
    rng=np.random.default_rng(learner_seed+11)
    used=[]
    views={"selected":()}
    if treatment=="TRANSFER_FULL":
        views.update(block_channel_0=(0,),block_channel_1=(1,),block_both=(0,1),restore_channel_0=())
    c_lock={}
    for t in range(P["budget"]["C"]+1):
        if t in P["C_stages"]:
            if id(core)!=core_id or core.token!=core_id:
                raise RuntimeError("learner object identity changed")
            h=checkpoint(core,path,f"C{t:02d}",trace)
            predictions={view:core.predict(xs,blocked=blocked).tolist() for view,blocked in
                         (views.items() if t==P["budget"]["C"] else (("selected",()),))}
            if t==P["budget"]["C"] and treatment=="TRANSFER_FULL":
                np.testing.assert_array_equal(predictions["selected"],predictions["restore_channel_0"])
            route=core.routing().tolist() if isinstance(core,Core) else [False,False]
            info={"active_channels":route,"held":sorted(getattr(core,"quarantine",[])),
                  "mapping":core.mapper.export() if core.mapper else None,
                  "same_object_token":core.token}
            c_lock[t]=prediction_lock(oracle,path,"C",t,predictions,h,hashes,core,info)
        if t==P["budget"]["C"]:
            break
        if t==0:
            lock(path/"passive.json",oracle.send("passive"))
        menu=oracle.send("menu")
        guided=treatment not in {"QUERY_BLOCK","SCRATCH_C","GENERAL_NEURAL","TRANSFER_BLOCK","TUNE"}
        selection,local,previous,var,score=core.question(menu,rng,guided)
        if matched is not None:
            selection=matched[t]
        i,a=selection
        p={"local":local.tolist(),"source":previous.tolist(),"map_variance":var.tolist(),"scores":score.tolist(),
           "active_source":core.routing().tolist() if isinstance(core,Core) else [False,False],
           "choice_origin":"EXTERNAL_RESEARCH_AGENT" if matched is not None else
             ("PROTOMIND_CORE_GENERATED" if guided else "HUMAN_SPECIFIED_PRIOR"),
           "prior_commitment":"C_000","query_scope":"menu-level intervention"}
        row=probe(oracle,path,"C",t,menu,selection,p,core)
        core.learn_target(row,previous[i,a])
        used.append(selection)
        peak=[max(peak[0],proc.memory_info().rss),max(peak[1],oracle.process.memory_info().rss)]
    retention_hash=None
    if source:
        heads={phase:core.models[phase].predict(source_contexts[phase]).tolist() for phase in ARCHIVE_NAMES}
        for phase in ARCHIVE_NAMES:
            np.testing.assert_array_equal(heads[phase],source_predictions[phase])
        retention_hash=lock(path/"PREDICTION_LOCKS"/"retention.json",{"predictions":heads,"source":source["trace"],
                                                                   "C_final":c_lock[P["budget"]["C"]]})
    actions={}
    if do_goals:
        for view,blocked in views.items():
            actions[view]=sum(goal_episode(oracle,path,core,view,k,c_lock[P["budget"]["C"]],blocked)
                              for k in range(P["budget"]["goal_count"]))
    score=oracle.send("score",retention_hash)
    if do_goals:
        assert actions=={v:sum(j["actions"] for j in gs) for v,gs in score["goals"].items()}
    resources={"learner_cpu_seconds":time.process_time()-clocks[0],"evaluator_cpu_seconds":oracle.cpu()-clocks[1],
        "wall_seconds":time.perf_counter()-clocks[2],"learner_peak_sampled_rss":peak[0],
        "evaluator_peak_sampled_rss":peak[1],"source_samples":source["samples"] if source else 0,
        "source_candidate_reads":source["candidate_reads"] if source else 0,
        "inherited_learner_cpu_seconds":source["coreside_cpu_seconds"] if source else 0,
        "inherited_evaluator_cpu_seconds":source["evaluator_cpu_seconds"] if source else 0,
        "query_actions":len(used),"candidate_reads":len(used)*P["budget"]["menu"],"passive_reads":8,
        "goal_actions":actions,"abstentions":0,
        "target_ridge_solves":core.models["C"].solves if isinstance(core,Core) else 0,
        "linear_map_dense_terms":core.mapper.work_terms if core.mapper else 0,
        "neural_updates":getattr(core,"updates",0),"neural_train_linear_terms":getattr(core,"training_terms",0),
        "neural_infer_context_actions":getattr(core,"eval_context_actions",0)}
    result={"seed":seed,"family":family,"arm":treatment,"lineage":trace,"source_receipt":source,
            "C_history_sha256":digest(core.rows["C"]),"C_choices":used,"final_PREDICTION_LOCKS":c_lock,
            "dependency_events":core.events,"resource":resources,"evaluation":score,
            "final_routing":core.routing().tolist() if isinstance(core,Core) else [False,False],
            "quarantined":sorted(getattr(core,"quarantine",[]))}
    lock(path/"result.json",result)
    return result


def tune(oracle,root,hashes):
    recipes=[(24,.010),(24,.025),(48,.010),(48,.025)]
    all_results=[]
    for ind,recipe in enumerate(recipes):
        m=[]
        for j,(fam,seed) in enumerate(P["tuning_roots"].items()):
            learn_seed=58054+j
            brain=Neural(learn_seed,f"tuning-{ind}-{fam}",recipe)
            res=target(oracle,root/f"tune_{ind}_{fam}",brain,seed,fam,"TUNE","related",hashes,learn_seed,do_goals=False)
            m.append(res["evaluation"]["scores"]["18"]["selected"]["mse"])
        all_results.append({"recipe":recipe,"validation_mean":float(np.mean(m)),"mse_by_tuning_root":m})
    winner=int(np.argmin([i["validation_mean"] for i in all_results]))
    lock(root/"TUNING.json",{"options":all_results,"winner":winner,"development_only":True})
    return recipes[winner]


def campaign(oracle,out,hashes):
    recipe=tune(oracle,out,hashes)
    finished=[]
    for j,(family,seeds) in enumerate(P["roots"].items()):
        for i,seed in enumerate(seeds):
            learn_seed=56901+10*j+i
            root=out/f"{family}_{seed}"
            root.mkdir()
            original,context,forecast,source=run_sources(oracle,root/"source_related",
                                     seed,family,learn_seed,"related",hashes)
            control,uc,uf,unrelated=run_sources(oracle,root/"source_unrelated",
                                     seed,family,learn_seed,"unrelated",hashes)
            fork=copy.deepcopy(original)
            arms=P["arms"]+(["FORCE_INTEGRATE"] if family==P["force_arm_family"] else [])
            linked=None
            for arm in arms:
                s,c,f=source,context,forecast
                initial_trace=None
                src_kind="related"
                if arm=="TRANSFER_FULL":
                    model=original
                    initial_trace=source["trace"]
                elif arm=="RANDOM_SOURCE":
                    model=control
                    initial_trace=unrelated["trace"]
                    s,c,f=unrelated,uc,uf
                    src_kind="unrelated"
                elif arm=="SCRATCH_C":
                    model=Core(learn_seed,f"{family}-{seed}-scratch",P["bounds"])
                    s,c,f=None,None,None
                elif arm=="GENERAL_NEURAL":
                    model=Neural(learn_seed,f"{family}-{seed}-neural",recipe)
                    s,c,f=None,None,None
                else:
                    model=copy.deepcopy(fork)
                    model.token=id(model)
                    model.identity=f"{family}-{seed}-{arm}-fork"
                result=target(oracle,root/arm,model,seed,family,arm,src_kind,hashes,learn_seed,
                              s,c,f,linked if arm in {"TRANSFER_BLOCK","FORCE_INTEGRATE"} else None,initial_trace=initial_trace)
                if arm=="TRANSFER_FULL":
                    linked=result["C_choices"]
                finished.append(f"{family}_{seed}/{arm}")
                print(f"{finished[-1]} {result['evaluation']['scores']['18']['selected']['mse']:.6f}",flush=True)
    return finished


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out=a.out.resolve()
    a.out.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    hashes={p.name:file_hash(p) for p in (HERE/"core.py",HERE/"neural.py",HERE/"world.py",HERE/"evaluator.py",
                                        HERE/"study.py",HERE/"H005_PROTOCOL.json",HERE.parent/"p18_open_concept_h004/wire.py")}
    lock(a.out/"RUN.json",{"protocol":P,"source_hashes":hashes,"python":sys.version,"torch":torch.__version__,
        "platform":platform.platform(),"numpy":np.__version__,"started_utc_ns":time.time_ns(),"learner_pid":os.getpid()})
    try:
        with Oracle() as oracle:
            lock(a.out/"PROCESS.json",{"learner":os.getpid(),"evaluator":oracle.p.pid,
                                      "boundary":"separate processes; same account and filesystem"})
            done=campaign(oracle,a.out,hashes)
    except Exception:
        lock(a.out/"FAILED.json",{"traceback":traceback.format_exc()})
        raise
    lock(a.out/"COMPLETED.json",{"arms":done,"failed":0,"state":P["status"]})


if __name__=="__main__":
    main()
