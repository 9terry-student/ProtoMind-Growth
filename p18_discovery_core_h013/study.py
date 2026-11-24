"""Evidence acquisition, locked crossover, and phase-gated sequential discovery."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from itertools import product
from uuid import uuid4

import numpy as np
import psutil
import torch

from .audit import PKG, load, sha
from .core import Warm, Learner, canonical, digest, optimize_replay, optimize_patch, export, tensor, xrows

ACQUISITION={"E_CORE":"full","E_RANDOM":"random","E_ENSEMBLE":"generic","E_DISCRIMINATION":"discrimination"}
CROSS=("CORE_REVISION","GENERAL_REVISION","HEAD_ONLY","FULL_ROBUST_REPLAY","COW_LEARNED","COW_RANDOM","FIXED_MODULE")
SEQUENTIAL={"BATCH_FULL":"batch","SEQUENTIAL_FEEDBACK_BLOCK":"feedback_block",
            "SEQUENTIAL_FEEDBACK_RESTORE":"feedback_restore","SEQUENTIAL_RIVAL_CONTENT_SWAP":"swap"}
MEMORY={"DISCOVERY_MEMORY_BLOCK":"memory_block","DISCOVERY_MEMORY_CONTENT_SWAP":"swap",
        "DISCOVERY_MEMORY_RESTORE":"memory_restore"}


def atomic(path,data):
    tmp=path.with_name(path.name+"."+uuid4().hex+".tmp")
    with tmp.open("wb") as f:
        f.write(canonical(data)+b"\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class RPC:
    def __init__(self,path):
        self.log=path.open("xb")
        self.proc=subprocess.Popen([sys.executable,"-m","p18_discovery_core_h013.evaluator"],
               cwd=PKG.parent,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding="utf-8")
        self.seq=0

    def record(self,event,data,durable=False):
        self.log.write(canonical({"event":event,"data":data})+b"\n")
        self.log.flush()
        if durable:
            os.fsync(self.log.fileno())

    def call(self,op,**kw):
        self.seq+=1
        q={"op":op}|kw
        locked=op in ("score","query","act")
        self.record("lock" if locked else "request",{"seq":self.seq,"sha256":digest(q),"request":q},locked)
        self.proc.stdin.write(json.dumps(q)+"\n")
        self.proc.stdin.flush()
        line=self.proc.stdout.readline()
        if not line:
            raise RuntimeError(self.proc.stderr.read())
        r=json.loads(line)
        self.record("response",{"seq":self.seq,"response":r})
        if not r["ok"]:
            raise RuntimeError(r)
        return r["data"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)
        self.log.close()


def tstart():
    return time.process_time(),time.perf_counter()


def usage(t):
    mem=psutil.Process().memory_info()
    return {"cpu_s":time.process_time()-t[0],"wall_s":time.perf_counter()-t[1],
            "rss_end":mem.rss,"lifetime_peak_working_set":getattr(mem,"peak_wset",None)}


def checkpoint(folder,data):
    path=folder/(data["sha256"]+".json")
    if not path.is_file():
        atomic(path,data)
    return data["sha256"]


def pick(chooser, menu, used, policy, alternative=None, exclude=False):
    mu,_,yp,posterior,epi,noise=chooser.forecast(menu,exclude_archive=exclude)
    if policy=="random":
        scores=chooser.rng.random(len(menu))
    elif policy=="generic":
        second,_,_,_,sig,_=alternative.forecast(menu)
        scores=np.mean(abs(mu-second)+.65*(epi+sig),axis=1)
    elif policy=="discrimination":
        spread=((yp-mu)**2).mean(2)
        scores=(spread*posterior[:,None]).sum(0)
    else:
        contrast=np.linalg.norm(yp-mu,axis=2)
        scores=((contrast*posterior[:,None]).sum(0)+.25*epi.mean(1))/(.16+noise.mean(1))
    scores=np.asarray(scores).copy()
    scores[used]=-np.inf
    ix=int(np.argmax(scores))
    lock={"hypotheses":chooser.modes,"weights":posterior.tolist(),"forecasts":yp[:,ix,:].tolist(),
          "selected_mean":mu[ix].tolist(),"noise_sd":noise[ix].tolist(),"model_sd":epi[ix].tolist(),
          "selected_score":float(scores[ix])}
    if alternative is not None:
        lock["generic_competitor"]=second[ix].tolist()
    return ix,lock


def acquire(ev,warm,folder,p,menu,name,policy):
    start=tstart()
    actual=Learner(warm)
    if policy in ("feedback_block","feedback_restore","batch","swap","random","generic"):
        chooser=Learner(warm,kind="generic" if policy=="generic" else "core",
                        effect="swap" if policy=="swap" else "normal")
    else:
        chooser=actual
    alternate=Learner(warm,"fixed") if policy=="generic" else None
    initial=checkpoint(folder,actual.seal())
    old_selector=checkpoint(folder,chooser.seal())
    trace=[]; rows=[]; used=[]; planned=[]; restore=None; values_count=0
    q_budget=p["queries"]
    if policy=="batch":
        for _ in range(q_budget):
            i,lock=pick(chooser,menu,used,"full")
            used.append(i); planned.append((i,lock))
        values_count=q_budget
        ev.record("batch_preregistered",{"arm":name,"warm":warm.seal["sha256"],"choices":planned},True)
        used=[]
    for step in range(q_budget):
        if policy in ("feedback_restore","memory_restore") and step==q_budget//2:
            previously_blocked=checkpoint(folder,chooser.seal())
            chooser=Learner.restore(warm,load(folder/(initial+".json")))
            for r in rows:
                chooser.update(r)
            recovered=checkpoint(folder,chooser.seal())
            assert recovered==actual.seal()["sha256"]
            restore={"before_blocked":previously_blocked,"after_replay":recovered,"matches_same_observations":True,
                     "observations_sha256":digest(rows),"history_size":len(rows),"blocked_path":policy}
            ev.record("restore",{"arm":name,**restore},True)
        if planned:
            i,lock=planned[step]
        else:
            use="full" if policy not in ("random","generic","discrimination") else policy
            exclude=policy=="memory_block" or (policy=="memory_restore" and restore is None)
            i,lock=pick(chooser,menu,used,use,alternate,exclude)
            values_count+=1
        before=chooser.seal()["sha256"]
        obs=ev.call("query",arm=name,id=i,repeat=0,question=lock)["observation"]
        used.append(i)
        rows.append(obs)
        actual.update(obs)
        if chooser is not actual and policy not in ("batch","feedback_block") and (
                policy!="feedback_restore" or restore is not None):
            chooser.update(obs)
        if alternate is not None:
            # The two general estimators share evidence but use different continuous feature heads.
            alternate.update(obs)
        trace.append({"step":step,"id":i,"reason":lock,"observed":obs,"selector_before":before,
                      "selector_after":chooser.seal()["sha256"],"actual_after":actual.seal()["sha256"],
                      "actual_support_after":actual.posterior().tolist(),
                      "selector_mode":policy})
    end=checkpoint(folder,actual.seal())
    if policy=="memory_restore":
        # Early questions excluded archive only; fitting always used the observations.
        assert restore is not None and restore["matches_same_observations"]
    return {"kind":policy,"warm":warm.seal["sha256"],"start":initial,"selector_start":old_selector,"after":end,
            "rows":rows,"evidence_sha256":digest(rows),"ids":used,"trace":trace,"restore":restore,
            "query_evaluations":values_count,"conditions_evaluated":values_count*len(menu),"reset_cost":len(rows),
            **usage(start)},actual


def assess(ev,learner,hold,arm,exclude=False):
    p,_,_,_,e,a=learner.forecast(hold,exclude_archive=exclude)
    return ev.call("score",arm=arm,predict=p.tolist(),mean_sd=e.tolist(),observation_sd=np.sqrt(e*e+a*a).tolist())


def online(ev, p, arm, forecast, *, risk=False):
    start=tstart(); logs=[]
    for g in range(p["goals"]):
        gid=arm+"-"+str(g)
        s=ev.call("goal_start",id=gid,i=g)
        x=s["x"]; history=[]
        for j in range(p["horizon"]):
            seq=np.asarray(list(product(range(3),repeat=min(2,p["horizon"]-j))))
            states=np.repeat(np.asarray(x)[None],len(seq),axis=0)
            cost=np.zeros(len(seq))
            for col in seq.T:
                rows=[{"x":a.tolist(),"a":int(b)} for a,b in zip(states,col)]
                y,states,ale=forecast(rows)
                cost+=(y[:,0]-s["target"])**2+p["action_surcharge"]*(col!=1)
                if risk:
                    cost+=ale[:,0]**2
            k=int(np.argmin(cost)); a=int(seq[k,0])
            observed=ev.call("act",id=gid,a=a,decision={"x":x,"short_plan":seq[k].tolist(),
                             "estimated_cost":float(cost[k]),"risk_cost":risk})
            history.append({"x":x,"action":a,"next":observed["x"]})
            x=observed["x"]
        logs.append(ev.call("goal_end",id=gid)|{"trajectory":history})
    return {"goals":logs,"success":float(np.mean([r["success"] for r in logs])),
            "regret":float(np.mean([r["info_regret"] for r in logs])),
            "clairvoyant_regret":float(np.mean([r["clairvoyant_regret"] for r in logs])),
            "actions":p["goals"]*p["horizon"],"replans":p["goals"]*(p["horizon"]-1),**usage(start)}


def plan_from(m,exclude=False,trans_block=False):
    def f(rs):
        y,n,_,_,_,noise=m.forecast(rs,exclude_archive=exclude)
        if trans_block:
            n=xrows(rs)@m.warm.raw_step
        return y,n,noise
    return f


def receive(ev,warm,folder,hold,name,evidence,algorithm,p,matched=False):
    start=tstart()
    cap=p["matched_cpu_cap_s"] if matched else p["arm_cpu_cap_s"]
    stop=start[0]+cap
    rows=evidence["rows"]
    modes={"CORE_REVISION":"core","GENERAL_REVISION":"general_versioned","HEAD_ONLY":"action_revision",
           "COW_LEARNED":"cow_learned","COW_RANDOM":"cow_random","FIXED_MODULE":"fixed"}
    slot=None
    deps=None
    if algorithm in ("FULL_ROBUST_REPLAY","HEAD_ONLY","COW_LEARNED","COW_RANDOM"):
        if algorithm=="FULL_ROBUST_REPLAY":
            net,done=optimize_replay(warm,rows,p["dense_max_updates"],stop)
        else:
            net,done,slot,deps=optimize_patch(warm,rows,p["dense_max_updates"],stop,algorithm)
        result=ev.call("score",arm=name,predict=net(tensor(xrows(hold)))[0].detach().tolist())
        obj={"weights":export(net),"source_sha256":warm.seal["sha256"],"optimizer_steps":done}
        last=checkpoint(folder,{"model":obj,"sha256":digest(obj)})
        before=warm.seal["sha256"]
        consumed=len(rows) if done else 0
        attempts=done
    else:
        m=Learner(warm,modes[algorithm])
        before=checkpoint(folder,m.seal())
        for row in rows:
            if time.process_time()>=stop:
                break
            m.update(row)
        attempts=len(m.rows)
        consumed=len(m.rows)
        result=assess(ev,m,hold,name)
        last=checkpoint(folder,m.seal())
    return result|{"receiver_initial":before,"receiver_final":last,"warm":warm.seal["sha256"],
                  "evidence_sha256":evidence["evidence_sha256"],"consumed":consumed,"requested":len(rows),
                  "fit_updates":attempts,"selected_copy_slot":slot,"learned_dependency":deps,"cpu_ceiling":cap,"matched_cpu_diagnostic":matched,**usage(start)}


def run_world(root,family,seed,p,fp,phase,prior_root):
    receipt=root/f"{family}_{seed}.json"
    if receipt.is_file():
        s=load(receipt)
        if s["fingerprint"]!=fp or not all(sha((root/s["attempt"]/n).read_bytes())==h for n,h in s["files"].items()):
            raise ValueError("Existing receipt does not match this execution")
        return receipt.name
    folder=root/(receipt.stem+"_"+uuid4().hex[:10])
    folder.mkdir()
    models=folder/"checkpoints"
    models.mkdir()
    ev=RPC(folder/"EXCHANGE.jsonl")
    summary={}
    try:
        ev.call("open",family=family,seed=seed)
        menu=ev.call("menu")["conditions"]
        hold=ev.call("hold",n=p["holdout"])["inputs"]
        details=ev.call("audit_design")
        if prior_root is None:
            rows=[ev.call("warm",stage=key,n=n)["rows"] for key,n in zip("ABC",p["warm"])]
            cal=ev.call("calibration",n=p["calibration_conditions"],repeats=p["calibration_repeats"])["rows"]
            ti=tstart()
            warm=Warm.train(seed,rows,cal,p["dense_training_steps"])
            warm_cpu=usage(ti)
        else:
            prior=load(prior_root/receipt.name)
            if prior["fingerprint"]!=fp:
                raise ValueError("Cannot mix historical experiment contracts")
            source=prior_root/prior["attempt"]
            for key,name in (("warm_file","WARM.json"),("acquisition_file","EVIDENCE.json")):
                if sha((source/name).read_bytes())!=prior[key]:
                    raise ValueError("Source artifact hash mismatch")
            warm=Warm(load(source/"WARM.json"))
            warm_cpu=prior["warm_cost"]
            evidence_existing=load(source/"EVIDENCE.json")
        atomic(folder/"WARM.json",warm.seal)
        summary["warm_cost"]=warm_cpu
        summary["baseline"]=assess(ev,Learner(warm),hold,"BEFORE_D")
        evidence={}
        if phase in ("cross","diagnostic"):
            for a,mode in ACQUISITION.items():
                evidence[a],_=acquire(ev,warm,models,p,menu,a,mode)
            crossover={
               src:{algo:receive(ev,warm,models,hold,src+"/"+algo,data,algo,p) for algo in CROSS}
               for src,data in evidence.items()}
            budget={
               src:{algo:receive(ev,warm,models,hold,"CPU/"+src+"/"+algo,data,algo,p,True)
                    for algo in ("CORE_REVISION","GENERAL_REVISION","FULL_ROBUST_REPLAY")}
               for src,data in evidence.items()}
            summary|={"crossover":crossover,"matched_cpu":budget}
        if phase in ("sequential","diagnostic"):
            question_data=evidence_existing if prior_root else evidence
            outcomes={}
            for name,a in (("SEQUENTIAL_FULL","E_CORE"),("SEQUENTIAL_RANDOM","E_RANDOM"),("SEQUENTIAL_GENERIC_ACTIVE","E_ENSEMBLE")):
                obs=question_data[a]
                m=Learner(warm)
                for x in obs["rows"]:
                    m.update(x)
                assert m.seal()["sha256"]==obs["after"]
                outcomes[name]=assess(ev,m,hold,name)|online(ev,p,name,plan_from(m))|{"evidence":obs["evidence_sha256"],"source":a,"question_cost":obs["cpu_s"]}
            for name,pol in SEQUENTIAL.items():
                evidence[name],m=acquire(ev,warm,models,p,menu,name,pol)
                outcomes[name]=assess(ev,m,hold,name)|online(ev,p,name,plan_from(m))|{"evidence":evidence[name]["evidence_sha256"],"source":name,"question_cost":evidence[name]["cpu_s"]}
            summary["sequential"]=outcomes
        if phase in ("memory","diagnostic"):
            question_data=evidence_existing if prior_root else evidence
            d=question_data["E_CORE"]
            m=Learner(warm)
            for x in d["rows"]:
                m.update(x)
            results={"DISCOVERY_MEMORY_FULL":assess(ev,m,hold,"DISCOVERY_MEMORY_FULL")|online(ev,p,"DISCOVERY_MEMORY_FULL",plan_from(m))|{"evidence":d["evidence_sha256"]}}
            for name,pol in MEMORY.items():
                evidence[name],v=acquire(ev,warm,models,p,menu,name,pol)
                results[name]=assess(ev,v,hold,name)|online(ev,p,name,plan_from(v))|{"evidence":evidence[name]["evidence_sha256"]}
            for name,effect in (("FORMATION_BLOCK","formation_block"),("EVIDENCE_USE_BLOCK","use_block")):
                v=Learner(warm,effect=effect)
                for x in d["rows"]:
                    v.update(x)
                ref=checkpoint(models,v.seal())
                results[name]=assess(ev,v,hold,name)|online(ev,p,name,plan_from(v))|{"evidence":d["evidence_sha256"],"final_model":ref}
            for name,ex,tr,risk in (("FINAL_PREDICTION_BLOCK",True,False,False),
                                   ("TRANSITION_PATH_BLOCK",False,True,False),("RISK_AS_COST",False,False,True)):
                results[name]=assess(ev,m,hold,name,exclude=ex)|online(ev,p,name,plan_from(m,ex,tr),risk=risk)|{"evidence":d["evidence_sha256"]}
            summary["memory"]=results
        atomic(folder/"EVIDENCE.json",evidence)
        perf=ev.call("cost")
    except Exception:
        import traceback
        (folder/"FAILED.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
    finally:
        ev.close()
    files={str(q.relative_to(folder).as_posix()):sha(q.read_bytes()) for q in folder.rglob("*") if q.is_file()}
    summary|={"family":family,"seed":seed,"phase":phase,"fingerprint":fp,"attempt":folder.name,
              "warm_file":files["WARM.json"],"acquisition_file":files["EVIDENCE.json"],"files":files,
              "evaluator":perf,"design_audit":details}
    atomic(receipt,summary)
    return receipt.name


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--phase",choices=("diagnostic","cross","sequential","memory"),required=True)
    arg.add_argument("--out",type=Path,required=True)
    arg.add_argument("--audit",type=Path,required=True)
    args=arg.parse_args()
    p=load(PKG/"H013_PROTOCOL.json")
    audited=load(args.audit)
    assert audited["passed"] and sorted(s for sec in ("families","tuning") for a in p[sec].values() for s in a)==audited["roots"]
    code={f.name:sha(f.read_bytes()) for f in sorted(PKG.glob("*.py"))}
    fp=digest({"sources":code,"protocol":p,"python":sys.version})
    out=args.out/args.phase
    out.mkdir(parents=True,exist_ok=True)
    parent=None
    if args.phase in ("sequential","memory"):
        parent=args.out/"cross"
        assert load(parent/"COMPLETE.json")["fingerprint"]==fp
        if args.phase=="memory":
            assert load(args.out/"sequential"/"COMPLETE.json")["fingerprint"]==fp
    lock=out/"ACTIVE.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        begin=time.perf_counter()
        table=p["tuning"] if args.phase=="diagnostic" else p["families"]
        with ProcessPoolExecutor(max_workers=6) as pool:
            tasks=[pool.submit(run_world,out,a,b,p,fp,args.phase,parent) for a,bs in table.items() for b in bs]
            results=[t.result() for t in tasks]
        if not (out/"COMPLETE.json").is_file():
            atomic(out/"COMPLETE.json",{"worlds":results,"fingerprint":fp,"hashes":code,"wall_s":time.perf_counter()-begin})
        print(args.phase,len(results),round(time.perf_counter()-begin,2),flush=True)
    finally:
        lock.unlink()


if __name__=="__main__":
    main()
