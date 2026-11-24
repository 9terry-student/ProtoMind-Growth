"""Run staged development panels with append-only lock journals and atomic receipts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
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

from .audit import PKG, read, sha
from .core import Core, canonical, digest
from .rivals import Neural


def atomic(path, data):
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with tmp.open("wb") as f:
        f.write(canonical(data)+b"\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class Evaluator:
    def __init__(self, path):
        self.log = path.open("ab")
        self.proc = subprocess.Popen([sys.executable,"-m","p18_wdg02_h010.evaluator"],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                    cwd=PKG.parent,encoding="utf-8")
        self.seq = 0

    def event(self,kind,data,locked=False):
        self.log.write(canonical({"event":kind,"data":data})+b"\n")
        self.log.flush()
        if locked:
            os.fsync(self.log.fileno())

    def call(self,op,**kw):
        req = {"op":op} | kw
        self.seq += 1
        lock = op in ("score","act")
        self.event("lock" if lock else "request",{"seq":self.seq,"sha256":digest(req),"request":req},lock)
        self.proc.stdin.write(json.dumps(req)+"\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(self.proc.stderr.read())
        value = json.loads(line)
        self.event("response",{"seq":self.seq,"response":value})
        if not value["ok"]:
            raise RuntimeError(value)
        return value["data"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)
        self.log.close()


def score(ev, key, predictor, inputs, core=None, stage="D"):
    x = np.asarray([row["x"] for row in inputs])
    a = np.asarray([row["a"] for row in inputs])
    pred = predictor(x,a)
    held = [False]*len(x) if core is None else core.should_hold(stage,x).tolist()
    return ev.call("score",key=key,prediction=pred.tolist(),held=held)


def online(ev, arm, predictor, dynamics, n, *, stage="D", hold=None):
    results = []
    action_traces = []
    for index in range(n):
        goal = f"{arm}:{stage}:{index}"
        state = ev.call("goal_start",id=goal,goal=index,stage=stage)
        x = np.asarray(state["x"])
        actions = []
        held = 0
        for t in range(state["horizon"]):
            # Two-step receding horizon; the realized observation replaces the simulated next state.
            seq = np.asarray(list(product(range(3),repeat=min(state["horizon"]-t,2))))
            plan_x = np.repeat(x[None,:],len(seq),axis=0)
            loss = np.zeros(len(seq))
            for action in seq.T:
                value = predictor(plan_x,action)[:,0]
                loss += (value-state["target"])**2+state["action_cost"]*(action!=1)
                plan_x = dynamics(plan_x,action)
            best = int(np.argmin(loss))
            abstains = hold is not None and bool(hold(x[None,:])[0])
            a = 1 if abstains else int(seq[best,0])
            held += int(abstains)
            pred = predictor(x[None,:],np.asarray([a]))[0].tolist()
            actual = ev.call("act",id=goal,a=a,decision={"x":x.tolist(),"prediction":pred,
                "planned":seq[best].tolist(),"plan_loss":float(loss[best]),"held":abstains})
            x = np.asarray(actual["x"])
            actions.append(a)
        results.append(ev.call("goal_finish",id=goal) | {"holds":held,"steps":len(actions)})
        action_traces.append(actions)
    return {"success":float(np.mean([v["success"] for v in results])),
            "oracle_success":float(np.mean([v["oracle_success"] for v in results])),
            "regret":float(np.mean([v["regret"] for v in results])),
            "cost":float(np.mean([v["cost"] for v in results])),
            "planning_calls":sum(v["steps"] for v in results),
            "replans_after_observation":sum(v["steps"]-1 for v in results),
            "online_holds":sum(v["holds"] for v in results),
            "action_traces":action_traces,"goals":results}


def run_world(family, seed, protocol, path, core_only, prior=None):
    ev = Evaluator(path/"EXCHANGE.jsonl")
    try:
        ev.call("open",family=family,seed=seed)
        rows = {}
        if prior:
            source_path, previous_run = prior
            sealed = read(source_path / "C.json")
            core = Core.restore(sealed)
            rows = {s: core.rows[s] for s in "ABC"}
            full_d = read(source_path / "RECURSIVE_FULL.json")
            d = full_d["state"]["rows"]["D"]
            zero = previous_run["zero_shot"]
            records = previous_run["arms"]
            ev.event("phase1_reused", {"artifact_path":source_path.name,"checkpoint":sealed["sha256"],
                     "arm_ids":sorted(records),"d_data":digest(d)},True)
        else:
            core = Core(seed)
            initial = core.seal()
            previous = initial["sha256"]
            atomic(path/"INITIAL.json",initial)
            for index,stage in enumerate(("A","B","C")):
                rows[stage] = ev.call("stage",stage=stage,n=protocol["stages"][stage],key=10+index)["rows"]
                ti = time.process_time()
                core.learn(stage,rows[stage])
                taken = time.process_time()-ti
                sealed = core.seal()
                ev.event("continuity",{"stage":stage,"before":previous,"after":sealed["sha256"],"cpu":taken})
                atomic(path/f"{stage}.json",sealed)
                previous = sealed["sha256"]
            records = {}
            full_d = None
        ho = ev.call("holdout",stage="D",n=protocol["holdout"],seed_key=42,key="D")["inputs"]
        if not prior:
            zero = score(ev,"D",lambda x,a:core.predict("C",x,a),ho,core,"C")
            d = ev.call("stage",stage="D",n=protocol["stages"]["D"],key=14)["rows"]
        shared_d = digest(d)
        settings = protocol["core_arms"][:5] if core_only else protocol["core_arms"]
        settings = [name for name in settings if name not in records]
        c_comp = bool(core.nodes["C.0"].parents)
        for arm in settings:
            wall, cpu = time.perf_counter(),time.process_time()
            flat = arm=="FLATTENED_EQUIVALENT"
            stage_core = core if arm=="RECURSIVE_FULL" else Core.restore(sealed)
            assert stage_core.seal()["sha256"]==sealed["sha256"]
            if arm=="STATIC_WITH_REVISION":
                stage_core = Core(seed)
                for stage in "ABC":
                    stage_core.learn(stage,rows[stage],"static")
            fork = stage_core.seal()["sha256"]
            if arm=="C_NODE_PRE_BLOCK":
                stage_core.blocked.add("C.0")
            if arm=="C_NODE_RESTORE":
                stage_core.blocked.add("C.0")
                ev.event("block_installed",{"arm":arm,"hash":stage_core.seal()["sha256"]},True)
                stage_core.blocked.remove("C.0")
            if arm in ("C_NODE_RANDOM","C_NODE_CONTENT_SWAP"):
                stage_core.replace_c("random" if arm=="C_NODE_RANDOM" else "content")
            if arm=="C_NODE_POST_BLOCK":
                stage_core = Core.restore(full_d)
                stage_core.blocked.add("C.0")
            pre = stage_core.seal()
            mode = {"ATOMIC_ONLY":"atomic","STATIC_WITH_REVISION":"static"}.get(arm,"recursive")
            if arm!="C_NODE_POST_BLOCK":
                stage_core.learn("D",d,mode,flat)
            end = stage_core.seal()
            if arm=="RECURSIVE_FULL":
                full_d = end
            atomic(path/(arm+".json"),end)
            predictor = lambda x,a:stage_core.predict("D",x,a,flat)
            vals = score(ev,"D",predictor,ho,stage_core)
            go = online(ev,arm,predictor,stage_core.step_predict,protocol["online_goals"],
                        hold=lambda x:stage_core.should_hold("D",x))
            rss = psutil.Process().memory_info().rss
            elapsed = time.process_time()-cpu
            records[arm] = vals | go | {"fork":fork,"pre_d":pre["sha256"],"after":end["sha256"],
                "d_obs":shared_d,"C_composed":c_comp,"D_parents":stage_core.nodes["D.0"].parents,
                "C_used":("C.0" in stage_core.nodes["D.0"].parents and c_comp),
                "cpu_s":elapsed,"wall_s":time.perf_counter()-wall,"rss_bytes":rss,
                "params":sum(len(node.coef) for node in stage_core.nodes.values())+stage_core.w.size+stage_core.b.size+stage_core.transition.size,
                "model_bytes":len(canonical(end)),"training_rows":sum(map(len,rows.values()))+len(d),
                "within_cap":elapsed<=protocol["shared_cpu_ceiling_per_arm_s"] and rss<=protocol["shared_worker_rss_ceiling_bytes"]}
        for arm,cfg in ({} if core_only else protocol["rivals"]).items():
            wall,cpu = time.perf_counter(),time.process_time()
            model = Neural(seed,modular=arm!="REPLAY_NEURAL",width=cfg[0],steps=cfg[1])
            for stage in "ABC":
                model.learn(stage,rows[stage])
            model.learn("D",d)
            data = model.state()
            atomic(path/(arm+".json"),data)
            predictor = lambda x,a:model.predict("D",x,a)
            vals = score(ev,"D",predictor,ho)
            go = online(ev,arm,predictor,core.step_predict,protocol["online_goals"])
            elapsed,rss = time.process_time()-cpu,psutil.Process().memory_info().rss
            records[arm] = vals | go | {"cpu_s":elapsed,"wall_s":time.perf_counter()-wall,
                     "rss_bytes":rss,"params":model.param_count(),"model_bytes":len(canonical(data)),
                     "training_rows":sum(map(len,rows.values()))+len(d),"optimizer_steps":model.total_steps,
                     "within_cap":elapsed<=protocol["shared_cpu_ceiling_per_arm_s"] and rss<=protocol["shared_worker_rss_ceiling_bytes"]}
        revision = {}
        if family in ("R3","R4") and not core_only:
            # Both families receive the same paid C challenges; the detector gets no family label.
            c_after = ev.call("stage",stage="C_AFTER",n=protocol["revisions"]["calibration_c"],key=71)["rows"]
            d_after = ev.call("stage",stage="D_AFTER",n=protocol["revisions"]["adaptation_d"],key=72)["rows"]
            revision_inputs = ev.call("holdout",stage="D_AFTER",n=protocol["holdout"],seed_key=73,key="D_AFTER")["inputs"]
            for arm in ("RECURSIVE_FULL","STATIC_WITH_REVISION"):
                src = read(path/(arm+".json"))
                for label,enabled in (("selective",True),("unchanged",False)):
                    trial = Core.restore(src)
                    response = trial.selective_revision(c_after,d_after,enabled=enabled)
                    view = score(ev,"D_AFTER",lambda x,a:trial.predict("D",x,a),revision_inputs,trial)
                    payload = trial.seal()
                    atomic(path/f"{arm}_{label}_revision.json",payload)
                    revision[f"{arm}:{label}"] = response | view | {"before":src["sha256"],"after":payload["sha256"],
                        "untouched_ids":sorted(k for k,n in src["state"]["nodes"].items()
                          if digest(n)==digest(payload["state"]["nodes"][k]))}
        costs = ev.call("done")
        return {"family":family,"seed":seed,"phase1_core_only":core_only,"C_checkpoint":sealed["sha256"],
                "D_data":shared_d,"zero_shot":zero,"arms":records,"revision":revision,"evaluator":costs}
    finally:
        ev.close()


def worker(out,family,seed,protocol,fingerprint,core_only,phase):
    name = f"{family}_{seed}"
    completion = out/(name+".json")
    if completion.is_file():
        data = read(completion)
        if data["fingerprint"]!=fingerprint or any(
            sha((out/data["attempt"]/n).read_bytes())!=h for n,h in data["artifacts"].items()
        ):
            raise RuntimeError("Existing incompatible evidence")
        return name
    current = out/(name+"_"+uuid4().hex[:10])
    current.mkdir()
    try:
        prior = None
        if phase=="2":
            old = out.parent/"phase1"
            old_result = read(old/(name+".json"))
            src = old/old_result["attempt"]
            if old_result["fingerprint"]!=fingerprint or any(
                sha((src/n).read_bytes())!=h for n,h in old_result["artifacts"].items()
            ):
                raise RuntimeError("Phase 1 source evidence differs")
            prior = src,old_result["result"]
        result=run_world(family,seed,protocol,current,core_only,prior)
    except Exception:
        import traceback
        (current/"FAILURE.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
    artifacts = {p.name:sha(p.read_bytes()) for p in current.iterdir()}
    atomic(completion,{"fingerprint":fingerprint,"attempt":current.name,"artifacts":artifacts,"result":result})
    return name


@contextmanager
def owned(out):
    path = out/"ACTIVE.lock"
    with path.open("x") as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase",choices=("1","2","3"),required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--audit",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=6,choices=range(1,9))
    args = ap.parse_args()
    protocol = read(PKG/"H010_PROTOCOL.json")
    audited = read(args.audit)
    planned = sorted([v for vals in protocol["families"].values() for v in vals])
    if audited["status"]!="PASS" or planned!=audited["planned"]:
        raise RuntimeError("A matching passed seed audit is required")
    files = {p.name:sha(p.read_bytes()) for p in sorted(PKG.glob("*.py"))}
    fp = digest({"source":files,"protocol":protocol,"version":sys.version})
    if args.phase!="1" and read(args.out / f"phase{int(args.phase)-1}" / "COMPLETE.json")["fingerprint"]!=fp:
        raise RuntimeError("Previous stage must have completed with the identical contract")
    out = args.out/("phase"+args.phase)
    out.mkdir(parents=True,exist_ok=True)
    allowed = {"R1","R2"} if args.phase!="3" else {"R3","R4","R5","R6"}
    with owned(out):
        begin = time.perf_counter()
        jobs = [(out,f,s,protocol,fp,args.phase=="1",args.phase) for f,ss in protocol["families"].items() for s in ss if f in allowed]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = [pool.submit(worker,*j) for j in jobs]
            done = [r.result() for r in results]
        complete = out/"COMPLETE.json"
        if not complete.exists():
            atomic(complete,{"fingerprint":fp,"source":files,"worlds":done,"wall_s":time.perf_counter()-begin})
        print(f"Phase {args.phase}: {len(done)} worlds, {time.perf_counter()-begin:.2f}s",flush=True)


if __name__=="__main__":
    main()
