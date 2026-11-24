"""Staged, bounded H012 development runner. Evaluator is an independent process."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np
import psutil
import torch

from .audit import PKG, read, sha
from .core import Core, canonical, digest, inputs
from p18_adaptive_core_h011.core import AdaptiveConceptCore
from p18_adaptive_core_h011.rivals import MultiStageNeuralRival


P1=("H011_FROZEN_GROWTH","H011_JOINT_FIXED_SLOTS","DENSE_JOINT","MODULAR_SMALL","MODULAR_NEURAL",
    "REPLAY_NEURAL","COADAPTIVE_MODULES","FIXED_FROZEN","FIXED_COADAPTIVE","GROWTH_FROZEN",
    "GROWTH_COADAPTIVE","RANDOM_GROWTH","ROUTING_ONLY","JOINT_NO_REPLAY","FLATTENED_EQUIVALENT","DENSE_SHORT")
REV={"DENSE_FULL_RETRAIN":"full_mse","DENSE_ROBUST_RETRAIN":"full_robust",
     "DENSE_ROBUST_DETECT":"detect_full","DENSE_SELECTIVE_HEAD_REVISION":"head",
     "DENSE_VERSIONED_REPLAY":"versioned_dense","MODULE_FREEZE":"head",
     "MODULE_COW_RANDOM":"random","MODULE_COW_LEARNED_DEP":"cow",
     "MODULE_COW_BLOCK":"blocked","ORACLE_DEP_DIAGNOSTIC":"oracle"}
UNIFIED=("UNIFIED_FULL","CONCEPT_REUSE_BLOCK","QUERY_PATH_BLOCK","REVISION_PATH_BLOCK","VERSION_MEMORY_BLOCK",
         "SEPARATE_COMPONENTS","DENSE_ALL_CAPABILITIES","RANDOM_QUERY","CONTENT_SWAP","RESTORE_ORIGINAL",
         "ENSEMBLE_QUERY","HETERO_ENSEMBLE","SURPRISE_QUERY","MEMORY_QUERY","INDEPENDENT_TRANSITION",
         "SELECTED_TRANSITION","TRANSITION_PATH_BLOCK","RISK_GATED")


def atomic(path,data):
    target=path.with_name(path.name+"."+uuid4().hex+".tmp")
    with target.open("wb") as f:
        f.write(canonical(data)+b"\n")
        f.flush()
        os.fsync(f.fileno())
    target.replace(path)


class Client:
    def __init__(self,path):
        self.f=path.open("xb")
        self.p=subprocess.Popen([sys.executable,"-m","p18_adaptive_core_h012.evaluator"],cwd=PKG.parent,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding="utf-8")
        self.i=0

    def log(self,event,data,flush=False):
        self.f.write(canonical({"event":event,"data":data})+b"\n")
        self.f.flush()
        if flush:
            os.fsync(self.f.fileno())

    def call(self,op,**kw):
        self.i+=1
        req={"op":op}|kw
        lock=op in ("score","query","act")
        self.log("lock" if lock else "request",{"seq":self.i,"sha256":digest(req),"request":req},lock)
        self.p.stdin.write(json.dumps(req)+"\n")
        self.p.stdin.flush()
        line=self.p.stdout.readline()
        if not line:
            raise RuntimeError(self.p.stderr.read())
        r=json.loads(line)
        self.log("response",{"seq":self.i,"response":r})
        if not r["ok"]:
            raise RuntimeError(r)
        return r["data"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=10)
        self.f.close()


def hold(ev,p,key,window,kind="HOLD"):
    return ev.call("hold",key=key,window=window,kind=kind,n=p["holdout"],seed_key=75 if kind=="HOLD" else 77)["rows"]


def score(ev,key,yp,xn,**kw):
    return ev.call("score",key=key,p=yp.tolist(),xn=xn.tolist(),**kw)


def start_timing():
    return time.process_time(),time.perf_counter()


def resource(start,model):
    m=psutil.Process().memory_info()
    return {"process_cpu_s":time.process_time()-start[0],"wall_s":time.perf_counter()-start[1],
            "worker_rss_at_end_bytes":m.rss,"worker_lifetime_peak_wset_bytes":getattr(m,"peak_wset",None),
            "parameters":model.parameter_count() if hasattr(model,"parameter_count") else model.param_count()}


def warm(ev,p):
    return [ev.call("rows",window=0,n=n,kind=s,key=i+101)["rows"] for i,(s,n) in enumerate(zip("ABC",p["warm_rows"]))]


def train_warm(core,rows,p,**settings):
    for data,steps in zip(rows,p["train_steps"]):
        core.train(data,steps,**settings)
    return core


def representation_phase(ev,p,seed):
    rows=warm(ev,p)
    ordinary=hold(ev,p,"base",0)
    unseen=hold(ev,p,"unseen",0,"UNSEEN")
    output={}
    full=None
    for arm in P1:
        t=start_timing()
        if arm.startswith("H011") or arm in ("MODULAR_SMALL","MODULAR_NEURAL","REPLAY_NEURAL"):
            if arm.startswith("H011"):
                mode="GROWTH_FULL" if "GROWTH" in arm else "LEARNABLE_FIXED_SLOTS"
                model=AdaptiveConceptCore(seed,mode=mode,steps=65)
            else:
                model=MultiStageNeuralRival(seed,arm)
            for stage,data in zip("ABC",rows):
                model.learn_stage(stage,data)
                if stage=="A":
                    x=np.asarray([r["x"] for r in ordinary]); a=np.asarray([r["a"] for r in ordinary])
                    a_before=model.predict("A",x,a).copy()
            def predict(rs,s="C"):
                x=np.asarray([r["x"] for r in rs]); a=np.asarray([r["a"] for r in rs])
                return model.predict(s,x,a),model.predict_next(x,a)
            retain_mode="same_pre_law_holdout_after_A_vs_after_C"
        else:
            model=Core(seed,mode="dense" if arm.startswith("DENSE") else "modules",
                       width=27 if arm.startswith("DENSE") else 13,
                       active=2 if (arm.startswith("GROWTH") or arm=="RANDOM_GROWTH") else 3)
            if arm=="FLATTENED_EQUIVALENT":
                model=full.fork()
                model.flat=True
                a_before=full._first_pred
            else:
                for j,(d,steps) in enumerate(zip(rows,p["train_steps"])):
                    if arm=="DENSE_SHORT":
                        steps=max(5,steps//3)
                    grow=("random" if arm=="RANDOM_GROWTH" else "residual") if (arm.startswith("GROWTH") or arm=="RANDOM_GROWTH") and j else None
                    model.train(d,steps,joint=not ("FROZEN" in arm or arm=="ROUTING_ONLY"),
                                replay=arm not in ("ROUTING_ONLY","JOINT_NO_REPLAY"),grow=grow)
                    if j==0:
                        a_before=model.predict(ordinary)[0].copy()
                if arm=="COADAPTIVE_MODULES":
                    full=model
                    model._first_pred=a_before
            predict=model.predict
            retain_mode="same_pre_law_holdout_after_A_vs_after_C"
        pred,nxt=predict(ordinary)
        trial=score(ev,"base",pred,nxt,before=a_before.tolist())
        ext=score(ev,"unseen",*predict(unseen))
        ret=score(ev,"base",a_before,nxt)
        output[arm]=trial|{"unseen_mse":ext["mse"],"prior_mse":ret["mse"],"prior_metric":retain_mode,
                         **resource(t,model),"rows_exposed":sum(map(len,rows)),
                         "steps":getattr(model,"optimizer_steps",None),"active_slots":getattr(model,"active",None)}
    return output


def online(ev,n,label,m,window,plan_core=None,trans_block=False,risk_gate=False):
    planner=plan_core or m
    goals=[]
    for goal in range(n):
        key=f"{label}-{window}-{goal}"
        s=ev.call("goal_start",id=key,i=goal,window=window)
        x=s["x"]
        actions=[]
        for j in range(3):
            seq=np.asarray(list(product(range(3),repeat=min(2,3-j))))
            xs=[x]*len(seq)
            err=np.zeros(len(seq))
            for column in seq.T:
                rows=[{"x":v,"a":int(a)} for v,a in zip(xs,column)]
                result,nxt=planner.predict(rows)
                if trans_block:
                    with torch.no_grad():
                        st=inputs(rows)
                        z=planner.net.latents(st,planner.active,block=0)
                        nxt=planner.net.transition(torch.cat([st,z.flatten(1)],1)).numpy()
                err+=(result[:,0]-s["target"])**2+.025*(column!=1)
                xs=nxt.tolist()
            i=int(np.argmin(err)); a=int(seq[i,0])
            risk=None
            if risk_gate:
                _,ale,epi=planner.uncertainty([{"x":x,"a":a}])
                risk=float(np.sqrt(ale*ale+epi*epi).max())
                if risk>.55:
                    a=1
            old=x
            x=ev.call("act",id=key,a=a,x=x,planned=seq[i].tolist(),estimated_cost=float(err[i]),decision_risk=risk)["x"]
            actions.append({"x":old,"a":a,"next":x,"held":risk is not None and risk>.55})
        goals.append(ev.call("goal_end",id=key)|{"actions":actions,"replans_after_observation":2})
    return {"success":float(np.mean([x["success"] for x in goals])),"regret":float(np.mean([x["regret"] for x in goals])),
            "cost":float(np.mean([x["cost"] for x in goals])),"goals":goals}


def scope_score(ev,key,m,rows,**kw):
    mu,ale,epi=m.uncertainty(rows)
    _,xs=m.predict(rows)
    return score(ev,key,mu,xs,epi=epi.tolist(),ale=ale.tolist(),**kw)


def select(m,menu,used,kind):
    p,ale,epi=m.uncertainty(menu)
    uncertainty=epi.mean(1)
    if kind=="random":
        v=m.random.random(len(menu))
    elif kind=="hetero":
        v=uncertainty/(.10+ale.mean(1))
    elif kind=="surprise" and m.stream:
        last=m.stream[-14:]
        err=np.linalg.norm(m.predict(last)[0]-np.asarray([x["y"] for x in last]),axis=1)
        xs=np.asarray([x["x"] for x in menu])
        ds=np.linalg.norm(xs[:,None]-np.asarray([x["x"] for x in last]),axis=2)
        v=err[ds.argmin(1)]
    elif kind=="memory" and m.archives:
        with torch.no_grad():
            old=m.raw(inputs(menu),routes=m.archives[-1])[0].numpy()
        v=np.linalg.norm(p-old,axis=1)
    elif kind=="full":
        v=uncertainty/(.11+ale.mean(1)) + .20*np.linalg.norm(p-m.fit_members[0](
            inputs(menu),m.active)[0].detach().numpy(),axis=1)
    else:
        v=uncertainty
    v=np.asarray(v).copy()
    v[list(used)]=-np.inf
    i=int(np.argmax(v))
    one=inputs([menu[i]])
    with torch.no_grad():
        alternatives=[candidate(one,m.active)[0][0].tolist() for candidate in m.fit_members]
        version=m.raw(one,routes=m.archives[-1])[0][0].tolist() if m.archives else None
    return i,{"uncertainty":uncertainty.tolist(),"locked_forecast":p[i].tolist(),
               "ensemble_alternatives":alternatives,"archived_forecast":version,"repeat_noise":ale[i].tolist()}


def companions(core,rows,steps):
    sampled=[r for part in rows for r in part]
    for k in range(2):
        fork=core.fork()
        rng=np.random.default_rng(np.random.SeedSequence([core.seed,119,k]))
        fork.train([sampled[j] for j in rng.integers(len(sampled),size=len(sampled))],steps,replay=False)
        core.fit_members.append(fork.net)


def revision_phase(ev,p,seed,folder):
    rows=warm(ev,p)
    repeats=ev.call("repeats",n=p["repeat_calibration_conditions"],replicates=p["replicates_per_condition"])["rows"]
    reference=hold(ev,p,"prior",0)
    windows=list(range(1,p["stream_windows"]+1))
    holdouts={j:hold(ev,p,f"window{j}",j) for j in windows}
    menus={j:ev.call("menu",n=p["query_menu"],window=j)["inputs"] for j in windows}
    bases={}
    for kind in ("modules","dense","independent","selected"):
        t=start_timing()
        device=Core(seed,"dense" if kind=="dense" else "modules",width=27 if kind=="dense" else 13,
                    share=kind if kind in ("independent","selected") else "all")
        for stage,(block,steps) in enumerate(zip(rows,p["train_steps"])):
            device.train(block,steps)
            snap=device.snapshot()
            if kind=="modules":
                atomic(folder/f"ABC_{stage}.json",snap)
                ev.log("continuity",{"stage":stage,"after":snap["sha256"]},True)
        device.calibrate(repeats)
        companions(device,rows,20)
        sealed=device.snapshot()
        atomic(folder/f"SEALED_{kind}.json",sealed)
        bases[kind]=device, sealed["sha256"], resource(t,device)
    # Outcomes of the fixed stream are kept out of the learner until its window forecast is locked.
    shared={j:ev.call("rows",n=p["rows_per_window"],window=j,key=200+j,kind="STREAM")["rows"] for j in windows}
    results={}
    for arm in [*REV,*(k for k in UNIFIED if k!="UNIFIED_FULL"),"UNIFIED_FULL"]:
        t=start_timing()
        base="dense" if arm.startswith("DENSE") else "modules"
        if arm=="INDEPENDENT_TRANSITION":
            base="independent"
        if arm=="SELECTED_TRANSITION":
            base="selected"
        init,seal,cost=bases[base]
        m=init if arm=="UNIFIED_FULL" else init.fork()
        assert m.snapshot()["sha256"]==seal
        is_unified=arm in UNIFIED
        query={"RANDOM_QUERY":"random","QUERY_PATH_BLOCK":"random","ENSEMBLE_QUERY":"ensemble",
               "HETERO_ENSEMBLE":"hetero","SURPRISE_QUERY":"surprise","MEMORY_QUERY":"memory"}.get(arm,"full")
        selected=int(np.argmax(m.dependencies(repeats).mean(axis=1))) if not m.net.dense else 0
        if arm in ("CONCEPT_REUSE_BLOCK","RESTORE_ORIGINAL"):
            m.block=selected
            ev.log("path_blocked",{"arm":arm,"slot":selected,"state":m.snapshot()["sha256"]},True)
            if arm=="RESTORE_ORIGINAL":
                m.block=None
                assert m.snapshot()["sha256"]==seal
        if arm=="CONTENT_SWAP":
            source=Core(seed,"modules")
            rotated=[r|{"y":rows[0][(j+1)%len(rows[0])]["y"]} for j,r in enumerate(rows[0])]
            source.train(rotated,30)
            with torch.no_grad():
                for s,dst in zip((source.net.w1,source.net.b1,source.net.w2,source.net.b2),
                                 (m.net.w1,m.net.b1,m.net.w2,m.net.b2)):
                    dst[selected].copy_(s[selected])
        p0,_=init.predict(reference)
        policy=REV.get(arm,"blocked" if arm=="REVISION_PATH_BLOCK" else "head" if m.net.dense else "cow")
        trails=[]
        for j in windows:
            early=scope_score(ev,f"window{j}",m,holdouts[j])
            observed=shared[j]
            chosen=[]
            query_rows=[]
            if is_unified:
                first=m if arm!="SEPARATE_COMPONENTS" else init
                for rep in range(p["query_budget"]):
                    i,reason=select(first,menus[j],set(chosen),query)
                    r=ev.call("query",window=j,n=p["query_menu"],i=i,repeat=0,reason=reason)
                    chosen.append(i)
                    query_rows.append(r)
            og=ev.call("oracle_change",window=j)["changed"] if arm=="ORACLE_DEP_DIAGNOSTIC" else None
            event=m.revise(observed+query_rows,policy,p["revision_steps"],oracle=og,memory=arm!="VERSION_MEMORY_BLOCK")
            late=scope_score(ev,f"window{j}",m,holdouts[j])
            trails.append({"window":j,"pre":early,"post":late,"event":event,"queries":chosen})
        current=scope_score(ev,"prior",m,reference,before=p0.tolist())
        go=online(ev,p["goals"],arm,m,windows[-1],init if arm=="SEPARATE_COMPONENTS" else None,
                  arm=="TRANSITION_PATH_BLOCK",arm=="RISK_GATED")
        snap=m.snapshot()
        atomic(folder/(arm+".json"),snap)
        results[arm]={"fork":seal,"final":snap["sha256"],"windows":trails,"prior":current,"goal":go,
                      "archive_restores":m.archive_return_uses,"snapshot_bytes":len(canonical(snap)),
                      "base_resources":cost,**resource(t,m)}
    return results


def run_world(folder,family,seed,p,fp,phase):
    file=folder/f"{family}_{seed}.json"
    if file.exists():
        j=read(file)
        assert j["fingerprint"]==fp and all(sha((folder/j["attempt"]/k).read_bytes())==h for k,h in j["files"].items())
        return file.name
    attempt=folder/(file.stem+"_"+uuid4().hex[:8])
    attempt.mkdir()
    ev=Client(attempt/"EXCHANGE.jsonl")
    try:
        ev.call("open",family=family,seed=seed)
        scores=representation_phase(ev,p,seed) if phase=="representation" or (phase=="diagnostic" and family=="NONLINEAR") else revision_phase(ev,p,seed,attempt)
        evaluator=ev.call("cpu")
    except Exception:
        import traceback
        (attempt/"FAILURE.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
    finally:
        ev.close()
    atomic(file,{"family":family,"seed":seed,"fingerprint":fp,"attempt":attempt.name,"arms":scores,
                 "evaluator":evaluator,"files":{x.name:sha(x.read_bytes()) for x in attempt.iterdir()}})
    return file.name


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--phase",choices=("diagnostic","representation","integrated"),required=True)
    args=parser.parse_args()
    p=read(PKG/"H012_PROTOCOL.json")
    audit=read(args.audit)
    assert audit["passed"] and p["eval"]==audit["eval"] and p["tuning"]==audit["tuning"]
    hashes={s.name:sha(s.read_bytes()) for s in PKG.glob("*.py")}
    fp=digest({"files":hashes,"proto":p})
    families=p["tuning"] if args.phase=="diagnostic" else {
        f:s for f,s in p["eval"].items() if (f in ("NONLINEAR","TRAP"))==(args.phase=="representation")}
    if args.phase=="integrated":
        gate=read(args.out/"REPRESENTATION_GATE.json")
        assert gate["passed"] and gate["fingerprint"]==fp,"Phase 1 prospective gate did not pass"
    dest=args.out/args.phase
    dest.mkdir(parents=True,exist_ok=True)
    lock=dest/"ACTIVE.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        t=time.perf_counter()
        with ProcessPoolExecutor(max_workers=6) as pool:
            fs=[pool.submit(run_world,dest,f,s,p,fp,args.phase) for f,rs in families.items() for s in rs]
            done=[j.result() for j in fs]
        if not (dest/"COMPLETE.json").exists():
            atomic(dest/"COMPLETE.json",{"worlds":done,"fingerprint":fp,"hashes":hashes,"wall_s":time.perf_counter()-t})
        if args.phase=="representation":
            worlds=[read(dest/f) for f in done]
            a=np.asarray([r["arms"]["COADAPTIVE_MODULES"]["mse"] for r in worlds])
            b=np.asarray([r["arms"]["DENSE_JOINT"]["mse"] for r in worlds])
            d=a-b
            ci=np.quantile(np.random.default_rng(12012).choice(d,(4000,len(d)),replace=True).mean(axis=1),[.025,.975])
            gate={"passed":bool(ci[1]<=.10 and a.mean()<=1.5*b.mean()),"fingerprint":fp,"n":len(a),
                  "module_mean":float(a.mean()),"dense_mean":float(b.mean()),"paired_ci95":ci.tolist()}
            atomic(args.out/"REPRESENTATION_GATE.json",gate)
            print(gate,flush=True)
        print(args.phase,len(done),round(time.perf_counter()-t,2),flush=True)
    finally:
        lock.unlink()


if __name__=="__main__":
    main()
