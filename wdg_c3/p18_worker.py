"""Numerical-only bridge around the frozen H006 native Core."""
from copy import deepcopy
import json
from pathlib import Path
import resource
import sys
from time import process_time

sys.path[:0] = ["/payload", "/code", "/deps", "/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check, digest, encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard

install_learner_import_guard()
import numpy as np
import torch
from p18_wdg01_h006.core import Core
from p18_wdg01_h006.neural import PretrainedNeural

torch.set_num_threads(1)
ARMS = {"H006_NATIVE","H006_REUSE_BLOCKED","H006_ALIGNMENT_BLOCKED","H006_GATE_DISABLED",
        "FRESH_CORE","SEPARATE_MODELS","STRONG_GENERAL_LEARNER"}


class Source:
    def __init__(self, seed, recipe):
        self.seed = seed
        self.recipe = recipe
        self.bounds = json.loads(Path("/config/learner_prior.json").read_bytes())["bounds"]
        self.base = Core(seed, "source", self.bounds)
        self.initial = digest(self.base.features.export())
        self.base.enter_source("A")
        self.base.enter_source("B")
        self.rng = np.random.default_rng(seed+733)

    def learn_source(self, phase, row):
        self.base.learn_source(phase, row)
        return {"revision": len(self.base.rows[phase]),
                "state_sha256": digest(self.base.models[phase].export()),
                "row_sha256": digest(row)}

    def integrate(self, validation_B):
        start = process_time()
        self.base.integrate(validation_B)
        bridge_cpu = process_time()-start
        self.strong = PretrainedNeural(self.seed, "neural", self.recipe, mode="ADAPT")
        start = process_time()
        self.strong.pretrain_on_sources(self.base.rows["A"], self.base.rows["B"])
        return {"rows_A": digest(self.base.rows["A"]), "rows_B": digest(self.base.rows["B"]),
                "bridge": self.base.bridge, "warm_start_cpu": bridge_cpu,
                "neural_pretrain_cpu": process_time()-start,
                "capsule_sha256": digest(self.base.capsule.export())}

    def begin(self):
        self.targets = {}
        for arm, treatment in (("H006_NATIVE","LEARNED_MAP_FULL"),("SEPARATE_MODELS","NONINTEGRATING")):
            model = deepcopy(self.base)
            model.start_target(treatment)
            self.targets[arm] = model
        fresh = Core(self.seed, "fresh", self.bounds)
        fresh.start_target("SCRATCH_C")
        self.targets["FRESH_CORE"] = fresh
        neural = deepcopy(self.strong)
        neural.start_target()
        self.targets["STRONG_GENERAL_LEARNER"] = neural
        self.rng = np.random.default_rng(self.seed+733)
        self.times = dict.fromkeys(self.targets, 0.)
        self.history = []
        return self.state()

    def state(self):
        target = self.targets["H006_NATIVE"]
        p = target.export_capsule_snapshot()
        return {"revision":len(target.rows["C"]), "history_sha256":digest(self.history),
                "state_sha256":digest(p), "routing":p["routing"],
                "source_record":[digest(target.models[k].export()) for k in "AB"]}

    def archive(self, phase, x):
        if not hasattr(self,"targets"):
            return {"native":self.base.models[phase].predict(x).tolist()}
        n = self.targets["H006_NATIVE"]
        return {"native":n.models[phase].predict(x).tolist(),
                "separate":self.targets["SEPARATE_MODELS"].models[phase].predict(x).tolist(),
                "strong":self.targets["STRONG_GENERAL_LEARNER"].predict_domain(x,phase).tolist()}

    def question(self, xs):
        model = self.targets["H006_NATIVE"]
        pick, local, previous, var, cost = model.question(xs, self.rng, True)
        return {"selection":pick,"local":local.tolist(),"previous":previous.tolist(),
                "variance":var.tolist(),"scores":cost.tolist(),"state":self.state(),
                "origin":"PROTOMIND_CORE_GENERATED"}

    def observe(self, row):
        self.history.append(row)
        for arm,model in self.targets.items():
            start=process_time()
            old = model.alternatives([row[0]])[1][0,row[1]]
            model.learn_target(row, old)
            self.times[arm] += process_time()-start
        check(all(m.rows["C"]==self.history for m in self.targets.values()),"C history mismatch")
        return self.state()

    def forecast(self, arm, x):
        check(arm in ARMS,"unknown arm")
        model = self.targets.get(arm, self.targets["H006_NATIVE"])
        kwargs = {}
        if arm == "H006_REUSE_BLOCKED":
            kwargs["blocked"] = (0,1)
        if arm == "H006_ALIGNMENT_BLOCKED":
            kwargs["override_map"] = (np.eye(3), [0,1,2])
        if arm == "H006_GATE_DISABLED":
            kwargs["force_mask"] = [True,True]
        value=model.predict(x, **kwargs)
        return {"pred":value.tolist(),"state":self.state()}

    def report(self):
        n = self.targets["H006_NATIVE"]
        sep = self.targets["SEPARATE_MODELS"]
        return {"state":self.state(),"route":n.routing_status(),"map":n.mapper.export(),
                "separate_map":sep.mapper.export(),"history_sha256":digest(self.history),
                "initial_features_sha256":self.initial, "events":n.events,
                "matches":all(m.rows["C"]==self.history for m in self.targets.values()),
                "learn_cpu":self.times,"neural_updates":self.targets["STRONG_GENERAL_LEARNER"].updates}


def boundary():
    import importlib.util
    routes = Path("/proc/net/route").read_text().splitlines()
    check(importlib.util.find_spec("p18_wdg01_h006.world") is None,"private import present")
    check(importlib.util.find_spec("p18_wdg01_h006.evaluator") is None,"private evaluator present")
    check(not Path("/vault").exists() and not Path("/mnt/c").exists(),"private paths mounted")
    try:
        Path("/payload/sandbox-write").write_bytes(b"probe")
    except OSError:
        readonly=True
    else:
        readonly=False
    check(readonly and len(routes)==1 and bool(sys.flags.isolated),"sandbox boundary")
    return {"runtime_isolated":True,"readonly":True,"private_sources_absent":True,
            "routes":len(routes)-1,"mount_namespace":str(Path("/proc/self/ns/mnt").readlink())}


for line in sys.stdin.buffer:
    try:
        x = json.loads(line)
        op = x.pop("operation")
        audit_core_ingress(x)
        if op=="boundary":
            out=boundary()
        elif op=="init":
            learner=Source(**x)
            out={"state":learner.initial}
        elif op in {"learn_source","integrate","begin","archive","question","observe","forecast","report"}:
            out=getattr(learner,op)(**x)
        else:
            raise ValueError("unsupported operation")
        r={"result":out,"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as exc:
        r={"error":type(exc).__name__+": "+str(exc)}
    sys.stdout.buffer.write(encode(r)+b"\n")
