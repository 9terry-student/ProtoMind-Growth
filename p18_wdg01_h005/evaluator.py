"""Private environment and scorer. Commands require hash-bound prospective files."""
import json
import sys
from pathlib import Path

import numpy as np

from p18_open_concept_h004.wire import file_hash
from .world import World


class Session:
    def __init__(self, args):
        self.cfg = args["config"]
        self.world = World(args["seed"], args["family"], args["stage"], self.cfg, args["source_kind"])
        self.source_kind = args["source_kind"]
        self.directory = Path(args["path"]).resolve()
        self.stage = args["stage"]
        self.step = 0
        self.menus = 0
        self.book = {}
        self.trace = []
        self.goals = {}
        self.running_goal = None

    def entry(self):
        return {"holdout":self.world.encode(self.world.holdout).tolist()}

    def attest(self, name, expected):
        p = self.directory / name
        if file_hash(p) != expected:
            raise ValueError("prediction commitment failed")
        return json.loads(p.read_bytes())

    def seal(self, n, expected):
        if n != self.step or n in self.book:
            raise ValueError("cannot backdate a forecast")
        payload = self.attest(f"PREDICTION_LOCKS/{self.stage}_{n:03d}.json",expected)
        if payload["n"] != n or payload["phase"]!=self.stage:
            raise ValueError("prediction contract mismatch")
        self.book[n] = expected
        return expected

    def passive(self):
        if self.stage!="C" or 0 not in self.book or self.step:
            raise ValueError("passive observation before first forecast")
        w=self.world
        return {"x":w.encode(w.passive).tolist(),"observations":w.passive_noise.tolist()}

    def menu(self):
        if self.stage=="C" and (self.step==0 or self.step==9) and self.step not in self.book:
            raise ValueError("missing forecast at required target boundary")
        if self.step>=self.cfg[self.stage] or self.menus!=self.step:
            raise ValueError("menu already issued or budget exhausted")
        self.menus+=1
        return self.world.encode(self.world.menus[self.step]).tolist()

    def act(self, receipt):
        if self.menus!=self.step+1:
            raise ValueError("action requires an issued menu")
        payload=self.attest(f"queries/{self.stage}_{self.step:03d}.json",receipt)
        i,a=payload["selected"]
        if not 0<=i<self.cfg["menu"] or a not in (0,1,2):
            raise ValueError("invalid action")
        w=self.world
        raw=w.menus[self.step,i]
        observed=w.mean(raw,self.step)[a]+w.noise[self.step,i,w.actions[a]]
        self.trace.append([self.step,i,a])
        self.step+=1
        return {"y":observed.tolist(),"receipt":receipt}

    def goal_start(self, view, index):
        if self.stage!="C" or self.cfg["C"] not in self.book or self.running_goal is not None:
            raise ValueError("goal requires a sealed target checkpoint")
        key=(view,index)
        if key in self.goals or not 0<=index<self.cfg["goal_count"]:
            raise ValueError("repeated or invalid goal")
        self.running_goal = (key, self.world.goals[index], 0, 0.0, [])
        return {"x":self.world.encode(self.world.goals[index]).tolist(),"channel":index%2,
                "target":.82,"horizon":self.cfg["goal_horizon"]}

    def goal_act(self, expected):
        if self.running_goal is None:
            raise ValueError("no goal is running")
        (view,index),x,t,total,trace=self.running_goal
        p=self.attest(f"goals/{view}_{index:02d}_{t:02d}.json",expected)
        if p["goal"]!=index or p["stage_step"]!=t or p["x"]!=self.world.encode(x).tolist():
            raise ValueError("goal state mismatch")
        action=p["action"]
        if action not in (0,1,2):
            raise ValueError("invalid goal action")
        w,c=self.world,index%2
        y,nx=w.potential_goal(index,t,x,action)
        realized=float(y[c])
        potential=max(float(w.potential_goal(index,t,x,a)[0][c]) for a in range(3))
        trace.append({"action":action,"gain":realized,"regret_one_step":potential-realized,
                      "wrong_action":bool(potential-realized>1e-10),"commit_sha256":expected})
        total+=realized
        done=total>=.82 or t+1>=self.cfg["goal_horizon"]
        if done:
            self.goals[view,index]={"success":bool(total>=.82),"actions":t+1,"gain":total,
                                   "oracle_return":w.goal_oracle(index,c),"channel":c,"steps":trace}
            self.running_goal=None
        else:
            self.running_goal=((view,index),nx,t+1,total,trace)
        return {"done":done,"gain":realized,"x":w.encode(nx).tolist(),"action_receipt":expected}

    def score(self, retained=None):
        if self.step!=self.cfg[self.stage] or self.step not in self.book or self.running_goal is not None:
            raise ValueError("outcomes require completed evaluation locks")
        w=self.world

        def metrics(pred,truth):
            arr=np.asarray(pred)
            if arr.shape!=truth.shape:
                raise ValueError("unexpected forecast shape")
            sq=(arr-truth)**2
            return {"mse":float(sq.mean()),"channels":sq.mean(axis=(0,1)).tolist()}
        scored={}
        truths={}
        for n, receipt in self.book.items():
            payload=self.attest(f"PREDICTION_LOCKS/{self.stage}_{n:03d}.json",receipt)
            truth=w.mean(w.holdout, n if n!=9 else 0)
            truths[str(n)]=truth.tolist()
            scored[str(n)]={k:metrics(v,truth) for k,v in payload["predictions"].items()}
            if self.stage=="C" and w.family=="W4" and n==9:
                scored["9_against_changed_law"]={k:metrics(v,w.mean(w.holdout,18))
                                                  for k,v in payload["predictions"].items()}
        kept={}
        if retained:
            p=self.attest("PREDICTION_LOCKS/retention.json",retained)
            for stage,pred in p["predictions"].items():
                old=World(w.seed,w.family,stage,self.cfg,self.source_kind)
                kept[stage]=metrics(pred,old.mean(old.holdout))
        discriminating=[]
        if w.family=="W3" and self.stage=="C":
            for t,i,a in self.trace:
                x=w.menus[t,i]
                p=w.response(x,alternate=False)[w.actions[a]]
                q=w.response(x,alternate=True)[w.actions[a]]
                discriminating.append(bool(np.max(np.abs(p-q))>=.25))
        a_world=World(w.seed,w.family,"A",self.cfg,self.source_kind)
        b_world=World(w.seed,w.family,"B",self.cfg,self.source_kind)
        return {"scope":"EVALUATOR_ONLY","scores":scored,"truth":truths,"retention":kept,
                "mapping_to_A":w.mapped_to(a_world),"mapping_to_B":w.mapped_to(b_world),
                "structural_family":w.family,"active_distinguishing":discriminating,
                "passive_equivalence_rmse":0.0 if w.family=="W3" and self.stage=="C" else None,
                "goals":{v:[x for (k,_),x in self.goals.items() if k==v] for v in sorted({v for v,_ in self.goals})},
                "meter":{"query_samples":self.step,"menu_reads":self.menus*self.cfg["menu"],
                         "cascade_goal_actions":sum(g["actions"] for g in self.goals.values())}}


def main():
    s=None
    for line in sys.stdin.buffer:
        msg=json.loads(line); cmd=msg.pop("op")
        if cmd=="open":
            s=Session(msg); out=s.entry()
        elif cmd=="quit":
            return
        else:
            handlers={"seal":s.seal,"passive":s.passive,"menu":s.menu,"act":s.act,
                      "goal_start":s.goal_start,"goal_act":s.goal_act,"score":s.score}
            out=handlers[cmd](*msg.get("args",[]))
        print(json.dumps(out,allow_nan=False,separators=(",",":")),flush=True)


if __name__=="__main__":
    main()
