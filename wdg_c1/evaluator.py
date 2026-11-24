"""Private scoring. Fresh law roots are fixed before any learner runs."""
import os
from pathlib import Path
import sys

import numpy as np
from wdg01a.common import check, digest
from wdg_multicore.contract import file_sha256
from wdg_multicore.isolation import sign_evaluator_receipt, utc_now_iso
from .worlds import find_tasks

ROOT=Path("/repo")
KEY=Path("/vault/custody")
VIEWS={"native":(False,False),"sensor":(True,False),"action":(False,True),
       "both":(True,True),"shift":(False,False),"A":(False,False)}


class Evaluator:
    def __init__(self,track,seed,design):
        self.track,self.seed,self.design=track,seed,design
        v=ROOT/"wdg_multicore/vendor"
        sys.path.insert(0,str(v/("p18_h004_eval" if track=="p18" else "track_b_v1010_eval")))
        self.sha=digest({p.name:file_sha256(p) for p in (Path(__file__),Path(__file__).with_name("worlds.py"))})
        self.seal=digest([track,seed,design,self.sha])
        self.scored,self.pre=set(),set()
        self.public={}
        self.domains=["A","native","sensor","action","both"]+(["shift"] if track=="p18" else [])
        if track=="p18":
            self.setup_p18()
        else:
            self.setup_tb()

    def setup_p18(self):
        from p18_open_concept_h004.world import World
        cfg=self.design["p18"]
        self.worlds={}
        a=World(self.seed,"C","native",cfg)
        for name in self.domains:
            if name=="A":
                w=a
            else:
                sensor,act=VIEWS[name]
                w=World(self.seed+713,"C","rotated_swapped",cfg)
                if not sensor:
                    w.q=np.eye(3)
                if not act:
                    w.actions=np.arange(2)
                for key in ("k","phase","gain","sign","zone"):
                    setattr(w,key,getattr(a,key))
                if name=="shift":
                    w.pools=w.pools*.55+np.asarray([.38,-.19,.15])
                    w.holdout=w.holdout*.55+np.asarray([.38,-.19,.15])
                    w.goals=w.goals*.55+np.asarray([.38,-.19,.15])
            self.worlds[name]=w
            self.public[name]={"observations":w.sensors(w.holdout).tolist(),
                               "goal_contexts":w.goal_observations().tolist()}

    def setup_tb(self):
        from tools.v1010_world import CrossAxisDynamicsWorld
        self.cls=CrossAxisDynamicsWorld
        self.spec,self.private_tasks,self.qualification=find_tasks(self.seed,self.design["qualification"])
        check(bool(self.private_tasks),"no eligible Track B tasks")
        self.seal=digest([self.seal,self.private_tasks,self.qualification])
        for name in self.domains:
            tasks=[]
            for src in self.private_tasks:
                t=dict(src)
                if name=="A":
                    t["seed"]=t["seed"]+17777
                    w=self.tb_world(t["seed"],"old",t["label"] in ("null","false_context"))
                    start=w.reset()
                    seq=np.full(t["horizon"],2)
                    end=self.end_tb(t["seed"],seq.tolist(),"native",t["label"] in ("null","false_context"))
                    t.update(start_obs=start.tolist(),goal=end[t["axis"]])
                map_s=self.sensor_map(name)
                tasks.append({"start_obs":[t["start_obs"][i] for i in map_s],
                              "goal":t["goal"],"axis":map_s.index(t["axis"]),"horizon":t["horizon"]})
            resets=np.random.default_rng(self.seed+910+(name=="A")*7777)
            cases=[]
            for i in range(5):
                reset=self.seed+900+i+(name=="A")*7000
                s=self.tb_world(reset,"old").reset().tolist()
                cases.append({"start":[s[j] for j in self.sensor_map(name)],"sequence":[self.action_map(name).index(int(x)) for x in resets.integers(5,size=3)]})
            self.public[name]={"tasks":tasks,"cases":cases}

    def sensor_map(self,view):
        return self.design["sensor_permutation"] if VIEWS[view][0] else list(range(6))

    def action_map(self,view):
        return self.design["action_permutation"] if VIEWS[view][1] else list(range(5))

    def tb_world(self,reset,kind,null=False):
        return self.cls(kind,reset,spec=self.spec,null_world=null)

    def end_tb(self, reset, sequence, view, null=False):
        w=self.tb_world(reset,"old",null)
        w.reset()
        for i in sequence:
            obs=w.step(self.action_map(view)[i])
        return obs[self.sensor_map(view)].tolist()

    def opening(self):
        return {"world_seal":self.seal,"evaluator_sha256":self.sha,"public":self.public,
                "mount_ns":os.readlink("/proc/self/ns/mnt"),"key_available":KEY.is_file()}

    def data(self,domain):
        check(domain in self.domains,"unknown domain")
        if domain!="A":
            check(self.pre==set(self.domains)-{"A"},"B outcomes before all pre-predictions")
        if self.track=="p18":
            w=self.worlds[domain]
            if domain=="A":
                return [{"kind":"initial_calibration","rows":w.train_rows()}]
            return [{"x":w.sensors(w.pools[i,0]).tolist(),"action":i%2,"y":w.query(i,0,i%2)}
                    for i in range(self.design["p18"]["menus"])]
        steps=self.design["tb_steps"]
        kinds=["old"]*16+["A"]*8+["B"]*8 if domain=="A" else ["old"]*self.design["tb_b_episodes"]
        out=[]
        for i,kind in enumerate(kinds):
            seed=self.seed+(1100 if domain=="A" else 2400)+i*17
            w=self.tb_world(seed,kind)
            axis_map=self.sensor_map(domain)
            start=w.reset()[axis_map].tolist()
            actions=np.random.default_rng(seed+27).integers(5,size=steps).tolist()
            outcomes=[w.step(self.action_map(domain)[a])[axis_map].tolist() for a in actions]
            out.append({"identity":f"ep-{domain}-{i}","start_obs":start,"actions":actions,"outcomes":outcomes})
        return out

    def p18_score(self,name,p):
        w=self.worlds[name]
        truth=w.mean_obs_order(w.holdout)
        goals=w.goal_observations()
        raw=w.goals[:,[0,*(1+w.actions)]]
        mean=w.mean_obs_order(raw)
        true_returns=np.stack([mean[:,0,a]+mean[:,a+1,b] for a in (0,1) for b in (0,1)],axis=1)
        out={}
        for model,points in p["point"].items():
            x=np.asarray(points)
            plan=p["plans"][model]
            menu=np.asarray(p["menu_predictions"][model]).reshape(len(goals),3,2)
            pred_returns=np.stack([menu[:,0,a]+menu[:,a+1,b] for a in (0,1) for b in (0,1)],axis=1)
            check(np.isfinite(x).all() and x.shape==truth.shape,"malformed forecasts")
            chosen=np.asarray(plan)[:,0]*2+np.asarray(plan)[:,1]
            oracle=np.argmax(true_returns,axis=1)
            actual=w.goal_outcomes(plan,.20)
            out[model]={"mse":float(np.mean((x-truth)**2)),
                        "action_rank_accuracy":float(np.mean(np.argmax(x,axis=1)==np.argmax(truth,axis=1))),
                        "oracle_plan_agreement":float(np.mean(chosen==oracle)),
                        "goal_model_rank_agreement":float(np.mean(np.argmax(pred_returns,axis=1)==oracle)),
                        "goal_success":float(np.mean(actual["success"])),"regret":actual["mean_regret"],
                        "choices":plan,"real_outcome":actual,"goal_return_truth":true_returns.tolist(),
                        "holdout_truth":truth.tolist()}
        return out

    def tb_score(self,name,p):
        public=self.public[name]
        true=[self.end_tb(self.seed+900+i+(name=="A")*7000,c["sequence"],name)
              for i,c in enumerate(public["cases"])]
        out={}
        for source,t,plan in zip(self.private_tasks,public["tasks"],p["plans"],strict=True):
            seq=plan["plan"]
            check(len(seq)==t["horizon"] and all(type(a) is int and 0<=a<5 for a in seq),"bad plan")
            reset=source["seed"]+(17777 if name=="A" else 0)
            label=source["label"]
            raw_null=label in ("null","false_context")
            obs=self.end_tb(reset,seq,name,raw_null)
            err=abs(obs[t["axis"]]-t["goal"])
            native=[self.action_map(name)[a] for a in seq]
            referred=[5+5*a+b for a,b in zip(seq,seq[1:])]
            physical=[5+5*a+b for a,b in zip(native,native[1:])]
            out[label]={"success":err<=self.design["qualification"]["tolerance"],"error":err,
                        "outcome":obs,"first":seq[0],"physical_first":native[0],
                        "slot_indices":referred,"physical_slot_indices":physical,
                        "required_slot":source.get("required_slot"),"without_best":source.get("without_best"),
                        "evaluator_physical_wrong_error":source.get("invalid_actual_error"),
                        "top5_physical":[[self.action_map(name)[a] for a in s] for s in plan["top5"]]}
        return {"mse":float(np.mean((np.asarray(p["point"])-true)**2)),
                "holdout_truth":true,"goals":out}

    def score(self, request):
        lock,hs,attempt=request["lock"],request["lock_sha256"],request["attempt"]
        p=lock["prediction"]
        name=p["domain"]
        check(digest(lock)==hs and p["world_seal"]==self.seal and p["evaluator_sha256"]==self.sha and
              p["public_sha256"]==digest(self.public[name]),"lock verification")
        check(attempt not in self.scored,"duplicate evaluation")
        phase=p["phase"]
        if phase=="pre":
            check(name not in self.pre,"double precommit")
            check({"native","fresh"}<=set(p["predictions"]),"missing main precommit controls")
        scorer=self.p18_score if self.track=="p18" else self.tb_score
        values={key:scorer(name,v) for key,v in p["predictions"].items()}
        if name!="A" and phase=="pre":
            self.pre.add(name)
        self.scored.add(attempt)
        receipt={"lock_sha256":hs,"attempt":attempt,"world_seal":self.seal,
                 "evaluator_sha256":self.sha,"evaluated_at":utc_now_iso(),"metrics":values}
        return sign_evaluator_receipt(receipt,KEY.read_bytes())

    def private_audit(self):
        check(self.pre==set(self.domains)-{"A"},"private audit before precommit")
        if self.track=="tb":
            return {"physics":self.qualification,"tasks":self.private_tasks}
        return {"views":list(self.domains),"source":"EXTERNAL_RESEARCH_AGENT"}
