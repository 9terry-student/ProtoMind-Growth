"""Pinned H006, numeric native inputs, and persistence of actual in-use models."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
import pickle
from pathlib import Path
import resource
import sys
from time import process_time

sys.path[:0]=["/repo","/payload","/deps","/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check,digest,encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()
from p18_wdg01_h006.core import Core
from p18_wdg01_h006.neural import PretrainedNeural
import numpy as np
import torch
torch.set_num_threads(1)


class Scope:
    def __init__(self, seed, recipe):
        self.seed=seed
        self.recipe=recipe
        self.bounds=json.loads(Path("/config/learner_prior.json").read_bytes())["bounds"]
        self.base=Core(seed,"fixed",self.bounds)
        for phase in "AB":
            self.base.enter_source(phase)
        self.rng=np.random.default_rng(seed+733)
        self.history=[]
        self.targets={}

    def source(self, phase, row):
        self.base.learn_source(phase,row)
        return {"revision":sum(len(x) for x in self.base.rows.values()),
                "state_sha256":digest(self.base.models[phase].export())}

    def integrate(self, validation):
        self.base.integrate(validation)
        self.neural=PretrainedNeural(self.seed,"neural",self.recipe,mode="ADAPT")
        self.neural.pretrain_on_sources(self.base.rows["A"],self.base.rows["B"])
        return self.base.bridge

    def begin(self, smoke=False):
        self.targets={}
        for arm, mode in (("H006_NATIVE","LEARNED_MAP_FULL"),("SEPARATE_MODELS","NONINTEGRATING"),
                          ("FRESH_CORE","SCRATCH_C")):
            x=(Core(self.seed,"fresh",self.bounds) if arm=="FRESH_CORE" else deepcopy(self.base))
            x.start_target(mode)
            self.targets[arm]=x
        if not smoke:
            self.targets["STRONG_GENERAL_LEARNER"]=deepcopy(self.neural)
            self.targets["STRONG_GENERAL_LEARNER"].start_target()
        self.history=[]
        self.rng=np.random.default_rng(self.seed+733)
        self.costs=dict.fromkeys(self.targets,0.)
        return self.state()

    def state(self):
        model=self.targets["H006_NATIVE"]
        obs=model.export()
        obs.pop("runtime_token",None)
        return {"revision":len(self.history),"state_sha256":digest(obs),"history_sha256":digest(self.history),
                "rng_sha256":digest(self.rng.bit_generator.state)}

    def archive(self, phase, x):
        return {"native":self.base.models[phase].predict(x).tolist() if not self.targets else
                self.targets["H006_NATIVE"].models[phase].predict(x).tolist()}

    def question(self, xs):
        m=self.targets["H006_NATIVE"]
        pair,a,b,var,scores=m.question(xs,self.rng,True)
        return {"selection":pair,"local":a.tolist(),"source":b.tolist(),"variance":var.tolist(),
                "scores":scores.tolist(),"state":self.state()}

    def observe(self, row, monitor=False):
        self.history.append(row)
        for arm,m in self.targets.items():
            started=process_time()
            old=m.alternatives([row[0]])[1][0,row[1]]
            m.learn_target(row,old,enable_shift_monitor=monitor)
            self.costs[arm]+=process_time()-started
        check(all(m.rows["C"]==self.history for m in self.targets.values()),"observation history mismatch")
        return self.state()

    def forecast(self, arm, x):
        kwargs={"H006_REUSE_BLOCKED":{"blocked":(0,1)},
                "H006_ALIGNMENT_BLOCKED":{"override_map":(np.eye(3),[0,1,2])},
                "H006_GATE_DISABLED":{"force_mask":[True,True]}}.get(arm,{})
        m=self.targets.get(arm,self.targets["H006_NATIVE"])
        return {"pred":m.predict(x,**kwargs).tolist(),"state":self.state()}

    def detail(self):
        m=self.targets["H006_NATIVE"]
        return {"state":self.state(),"routing":m.routing_status(),"events":m.events,"held":sorted(m.quarantine),
                "map":m.mapper.export() if m.mapper else None,"learn_cpu":self.costs,
                "per_arm_history":{a:digest(x.rows["C"]) for a,x in self.targets.items()}}

    def export(self,name):
        check(name.isascii() and name.replace("_","").isalnum(),"invalid checkpoint name")
        path=Path("/export")/(name+".pkl")
        raw=pickle.dumps({"state":self.__dict__,"torch_rng":torch.get_rng_state().numpy(),
                         "numpy_rng":np.random.get_state()},protocol=5)
        with path.open("xb") as f:
            f.write(raw)
        return {"sha256":sha256(raw).hexdigest(),"bytes":len(raw),"state":self.state()}

    def restore(self,sha):
        raw=Path("/incoming/state.bin").read_bytes()
        check(sha256(raw).hexdigest()==sha,"checkpoint SHA mismatch")
        recovered=pickle.loads(raw)
        self.__dict__.update(recovered["state"])
        torch.set_rng_state(torch.as_tensor(recovered["torch_rng"].copy()))
        np.random.set_state(recovered["numpy_rng"])
        return self.state()


def boundary():
    check(not Path("/vault").exists() and not Path("/mnt/c").exists()
          and importlib.util.find_spec("p18_wdg01_h006.world") is None
          and importlib.util.find_spec("p18_wdg01_h006.evaluator") is None
          and len(Path("/proc/net/route").read_text().splitlines())==1 and sys.flags.isolated,
          "learner/evaluator boundary violation")
    return {"separate":True,"mount":str(Path("/proc/self/ns/mnt").readlink())}


for line in sys.stdin.buffer:
    try:
        x=json.loads(line); op=x.pop("operation"); audit_core_ingress(x)
        if op=="init":
            learner=Scope(**x); data=True
        elif op=="boundary":
            data=boundary()
        elif op in {"source","integrate","begin","archive","question","observe","forecast","detail","export","restore"}:
            data=getattr(learner,op)(**x)
        else:
            raise ValueError("unsupported native operation")
        reply={"result":data,"cost":{"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    except Exception as exc:
        reply={"error":type(exc).__name__+": "+str(exc)}
    sys.stdout.buffer.write(encode(reply)+b"\n")
