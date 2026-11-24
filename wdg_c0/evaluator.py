"""Native-world private role. Only numeric public contexts cross to the learner."""
from pathlib import Path
from itertools import product
import os
import sys

import numpy as np
from wdg01a.common import check, digest
from wdg_multicore.contract import file_sha256
from wdg_multicore.isolation import sign_evaluator_receipt, utc_now_iso

ROOT = Path("/repo")
KEY = Path("/vault/custody")


class Evaluation:
    def __init__(self, track, scenario, design):
        self.track, self.design, self.scenario = track, design, scenario
        vendor = ROOT/"wdg_multicore/vendor"
        sys.path.insert(0,str(vendor/("p18_h004_eval" if track=="p18" else "track_b_v1010_eval")))
        self.world_sha = digest([track,scenario,design])
        self.code_sha = digest({p.name:file_sha256(p) for p in
                               (Path(__file__),ROOT/"wdg_c0/rpc.py")})
        self.seen = set()
        self.pre_scored = set()
        if track == "p18":
            from p18_open_concept_h004.world import World
            a = World(design["p18_a_seed"],"C","native",design["p18"])
            b = World(design["p18_b_seed"],"D" if scenario=="negative" else "C",
                      "rotated_swapped" if scenario=="remapped" else "native",design["p18"])
            for attr in ("k","phase","gain","sign","zone"):
                setattr(b,attr,getattr(a,attr))
            self.world = {"A":a,"B":b}
            self.public = {k:{"observations":w.sensors(w.holdout).tolist(),
                              "goal_contexts":w.goal_observations().tolist()} for k,w in self.world.items()}
        else:
            from tools.v1010_world import CrossAxisDynamicsSpec, CrossAxisDynamicsWorld
            self.cls = CrossAxisDynamicsWorld
            self.spec = CrossAxisDynamicsSpec(design["tb_spec_seed"],design["tb"]["regime"])
            self.public = {}
            self.meta = {}
            n = design["tb"]
            for domain in ("A","B"):
                first = design["tb_a_reset_seed" if domain=="A" else "tb_b_reset_seed"]+10000
                gen = np.random.default_rng(first)
                cases, tasks = [], []
                for i in range(n["holdout"]):
                    start = self.world_at(domain,first+i).reset()
                    seq = gen.integers(0,5,n["horizon"]).tolist()
                    cases.append({"start":self.sensor(domain,start),"sequence":seq})
                for i in range(n["goal_count"]):
                    seed = first+100+i
                    w = self.world_at(domain,seed)
                    start = self.sensor(domain,w.reset())
                    axis = (self.sensor_map(domain).index(int(self.spec.axes[2+(i%2)*3])))
                    witness = gen.integers(0,5,n["horizon"]).tolist()
                    actual = self.terminal(domain,seed,witness)
                    tasks.append({"start_obs":start,"axis":axis,"goal":actual[axis],"horizon":n["horizon"]})
                self.public[domain] = {"cases":cases,"tasks":tasks}
                self.meta[domain] = first

    def sensor_map(self,domain):
        return self.design["transform"]["tb_sensor"] if domain=="B" and self.scenario=="remapped" else list(range(6))

    def sensor(self,domain,state):
        return np.asarray(state)[self.sensor_map(domain)].tolist()

    def action(self,domain,value):
        return self.design["transform"]["tb_actions"][value] if domain=="B" and self.scenario=="remapped" else value

    def world_at(self,domain,seed,kind="ABC",disable=()):
        return self.cls(kind,seed,spec=self.spec,null_world=domain=="B" and self.scenario=="negative",
                        disable=disable)

    def terminal(self,domain,seed,sequence,disable=()):
        w = self.world_at(domain,seed,disable=disable)
        w.reset()
        end = [w.step(self.action(domain,a)) for a in sequence][-1]
        return self.sensor(domain,end)

    def metadata(self):
        return {"world_seal":self.world_sha,"evaluator_sha256":self.code_sha,
                "mount_ns":os.readlink("/proc/self/ns/mnt"),"key_access":KEY.is_file(),
                "public":self.public}

    def data(self,domain,index):
        # A replay may return the same exogenous observation packet, never holdout labels.
        if domain=="B":
            check(self.pre_scored == set(self.design["arms"]) - {"SEPARATE_MODELS"}, "B training before all B seals")
        if self.track == "p18":
            w = self.world[domain]
            if domain == "A":
                return {"kind":"initial_calibration","rows":w.train_rows()}
            action = index%2
            return {"x":w.sensors(w.pools[index,0]).tolist(),"action":action,"y":w.query(index,0,action)}
        n = self.design["tb"]
        first = self.design["tb_a_reset_seed" if domain=="A" else "tb_b_reset_seed"]
        seed = first+index
        kind = (["old"]*8+["A"]*8+["B"]*8)[index] if domain=="A" else "ABC"
        w = self.world_at(domain,seed,kind)
        start = self.sensor(domain,w.reset())
        rng = np.random.default_rng(seed+97)
        seq = rng.integers(0,5,n["length"]).tolist()
        return {"identity":f"w{domain}-{index:03d}","start_obs":start,"actions":seq,
                "outcomes":[self.sensor(domain,w.step(self.action(domain,a))) for a in seq]}

    def score(self,request):
        lock = request["lock"]
        plan = lock["prediction"]
        attempt = request["attempt"]
        sha = request["lock_sha256"]
        check(digest(lock)==sha and plan["world_seal"]==self.world_sha and
              plan["evaluator_sha256"]==self.code_sha,"mismatched evaluator lock")
        domain = plan["domain"]
        check((attempt,domain) not in self.seen,"repeated evaluator receipt")
        check(plan["public_sha256"]==digest(self.public[domain]),"changed public context")
        data = plan["predictions"]
        if self.track == "p18":
            w = self.world[domain]
            truth = w.mean_obs_order(w.holdout)
            metrics = {k:{"mse":float(np.mean((np.asarray(val)-truth)**2)),
                          "outcome":w.goal_outcomes(data["plans"][k],0.20)}
                       for k,val in data["point"].items()}
            for obj in metrics.values():
                outcome = obj["outcome"]
                outcome["reachable_success_rate"] = sum(
                    a and b for a,b in zip(outcome["success"],outcome["reachable_by_mean"]))/max(
                    1,sum(outcome["reachable_by_mean"]))
            result = {"metrics":metrics,"truth":truth.tolist()}
        else:
            first = self.meta[domain]
            truth = [self.terminal(domain,first+i,c["sequence"]) for i,c in enumerate(self.public[domain]["cases"])]
            goals=[]
            for i,(task,chosen) in enumerate(zip(self.public[domain]["tasks"],data["plans"],strict=True)):
                seq=chosen["sequence"]
                check(len(seq)==task["horizon"] and all(a in range(5) for a in seq),"invalid selected plan")
                actual=self.terminal(domain,first+100+i,seq)
                error=abs(actual[task["axis"]]-task["goal"])
                goals.append({"error":error,"success":error<=0.12,"terminal":actual,
                              "first_equals_native":seq[0]==chosen["first"]})
            result={"mse":float(np.mean((np.asarray(data["point"])-truth)**2)),"truth":truth,
                    "goals":goals,"goal_success_rate":sum(g["success"] for g in goals)/len(goals)}
        if domain == "B" and plan["phase"] == "B_pre":
            self.pre_scored.add(plan["arm"])
        self.seen.add((attempt,domain))
        return sign_evaluator_receipt({**result,"lock_sha256":sha,"attempt":attempt,
              "world_seal":self.world_sha,"evaluator_sha256":self.code_sha,"evaluated_at":utc_now_iso()},KEY.read_bytes())
