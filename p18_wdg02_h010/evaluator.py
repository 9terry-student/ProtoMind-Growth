"""Evaluator-only simulated worlds and private scoring server."""
from itertools import product
import json
import time
import sys
import numpy as np

FAMILIES = {"R1","R2","R3","R4","R5","R6"}
HORIZON = 3
SUCCESS_LOSS = 0.42
ACTION_COST = 0.025


class World:
    def __init__(self, seed, family):
        if family not in FAMILIES:
            raise ValueError(family)
        self.seed, self.family = seed, family
        rng = self.rng(1)
        self.mechanism = seed % 2
        self.frame = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        self.force = rng.normal(0, 0.38, (3, 4))
        self.offset = rng.uniform(-0.22, 0.22, 3)

    def rng(self, tag):
        return np.random.default_rng(np.random.SeedSequence([self.seed,tag]))

    def hidden(self, x, a, altered=False):
        p,q,r,s = np.asarray(x) @ self.frame
        if self.mechanism == 0:
            u = np.tanh(2.8*p + self.offset[a])
            v = np.sin(2.2*q + .36*(a-1))
            c = 0.78 * u*v + .53*u - .27*v*v
        else:
            u = np.sin(2.5*p + self.offset[a])
            v = np.tanh(2.4*q - .38*(a-1))
            c = .68 * (u + v) + .55 * np.tanh(3*(u-v))
        if altered and self.family=="R4":
            c = -.8*c + .48*r
        return u,v,c,r,s

    def truth(self, stage, x, a, missing=0.0):
        u,v,c,r,s = self.hidden(x,a,stage in ("C_AFTER","D_AFTER"))
        if stage == "A":
            return np.array([u, r-.4*s])
        if stage == "B":
            return np.array([v, r-.4*s])
        if stage.startswith("C"):
            return np.array([c, r-.4*s])
        y = 0.95*c + .52*c*c + (a-1)*(.45+.45*c) + .13*s
        if self.mechanism:
            y = np.sin(1.6*c + .62*(a-1)) + .41*c*(a-1) + .12*s
        if self.family=="R2":
            y = .78*u + .42*(a-1) + .12*r
        if self.family=="R3":
            y = (.1 if abs(s) <= .22 else -1.05)*c + .6*np.sin(2.4*r+.6*a)
        if self.family=="R6" and abs(r)>0.53:
            y += 1.0*missing
        return np.array([y, r-.4*s])

    def next_x(self,x,a,innovation):
        return np.clip(.72*np.asarray(x)+self.force[a]+innovation,-1.6,1.6)

    def withheld(self,x,a):
        u,v,*_ = self.hidden(x,a)
        return u > .3 and v > .3 and a==2

    def generate(self,stage,n,key,holdout=False):
        rng = self.rng(key)
        rows = []
        while len(rows) < n:
            x = rng.uniform(-1.15,1.15,4)
            a = int(rng.integers(0,3))
            if self.family=="R5" and stage.startswith("D") and self.withheld(x,a)!=holdout:
                continue
            u,v,c,r,s = self.hidden(x,a)
            if self.family=="R3" and stage=="D" and abs(s)>.22:
                continue
            if self.family=="R6" and stage=="D" and abs(r)>.67:
                continue
            missing = rng.choice([-1,1]) if not holdout else 0.0
            y = self.truth(stage,x,a,missing)
            if not holdout:
                y += rng.normal(0,.035,2)
            rows.append({"x":x.tolist(),"a":a,"y":y.tolist(),
                         "x_next":self.next_x(x,a,rng.normal(0,.09,4)).tolist()})
        return rows

    def goal_spec(self,i):
        rng = self.rng(601+i)
        return (rng.uniform(-1.1,1.1,4),float(rng.choice([-.7,-.3,.3,.7])),
                rng.normal(0,.19,(HORIZON,4)),rng.choice([-1,1],HORIZON))

    def loss(self,y,target,a):
        return (float(y[0])-target)**2 + ACTION_COST*(a!=1)

    def oracle(self, stage, i):
        x,target,innovations,missing = self.goal_spec(i)
        best = float("inf")
        reachable = False
        for seq in product(range(3),repeat=HORIZON):
            cur = x
            total = 0.0
            for t,a in enumerate(seq):
                reachable |= self.withheld(cur,a)
                total += self.loss(self.truth(stage,cur,a,missing[t]),target,a)
                cur = self.next_x(cur,a,innovations[t])
            best = min(best,total)
        return best,bool(reachable)


class Server:
    def __init__(self):
        self.world = None
        self.keys = {}
        self.goals = {}
        self.audit_counts = {"actions":0,"training_rows":0,"score_calls":0}

    def handle(self,r):
        op = r["op"]
        if op == "open":
            self.world = World(r["seed"],r["family"])
            return {"sensor_dim":4,"actions":[0,1,2],"out_dim":2}
        w = self.world
        if op == "stage":
            rows = w.generate(r["stage"],r["n"],r["key"])
            self.audit_counts["training_rows"] += len(rows)
            return {"rows":rows}
        if op == "holdout":
            rows = w.generate(r["stage"],r["n"],r["seed_key"],holdout=True)
            self.keys[r["key"]] = (r["stage"],rows)
            return {"inputs":[{"x":z["x"],"a":z["a"]} for z in rows]}
        if op == "score":
            self.audit_counts["score_calls"] += 1
            stage,rows = self.keys[r["key"]]
            error = (np.asarray(r["prediction"])-np.asarray([z["y"] for z in rows]))**2
            if error.shape != (len(rows),2):
                raise ValueError("Prediction size")
            held = np.asarray(r["held"])
            hidden = np.asarray([w.family=="R6" and abs(w.hidden(z["x"],z["a"])[3])>.53 for z in rows])
            avg = lambda x: float(x.mean()) if x.size else None
            return {"mse":avg(error[:,0]),"aux_mse":avg(error[:,1]),
                    "identified_mse":avg(error[~hidden,0]),"covered_mse":avg(error[~held,0]),
                    "held_identified":avg(held[~hidden]),"held_unidentified":avg(held[hidden]),
                    "unidentified_count":int(hidden.sum()),"n":len(rows)}
        if op == "goal_start":
            x,target,_,_ = w.goal_spec(r["goal"])
            self.goals[r["id"]] = [x, target, r["stage"], r["goal"],0,0.0]
            return {"x":x.tolist(),"target":target,"horizon":HORIZON,"action_cost":ACTION_COST}
        if op == "act":
            x,target,stage,idx,t,cost = self.goals[r["id"]]
            a = r["a"]
            if t >= HORIZON or a not in range(3):
                raise ValueError("Invalid action")
            _,_,innov,missing = w.goal_spec(idx)
            y = w.truth(stage,x,a,missing[t])
            next_x = w.next_x(x,a,innov[t])
            instantaneous = w.loss(y,target,a)
            cost += instantaneous
            self.goals[r["id"]] = [next_x,target,stage,idx,t+1,cost]
            self.audit_counts["actions"] += 1
            return {"x":next_x.tolist(),"y":y.tolist(),"step_loss":instantaneous,"done":t+1==HORIZON}
        if op == "goal_finish":
            _,_,stage,idx,t,cost = self.goals.pop(r["id"])
            if t != HORIZON:
                raise ValueError("Unfinished goal")
            oracle,reachable = w.oracle(stage,idx)
            return {"success":cost/HORIZON <= SUCCESS_LOSS,"cost":cost,
                    "regret":cost-oracle,"oracle_cost":oracle,"oracle_success":oracle/HORIZON<=SUCCESS_LOSS,
                    "withheld_reachable":reachable}
        if op == "done":
            return {"counts":self.audit_counts,"evaluator_cpu_s":time.process_time()}
        raise ValueError(op)


def main():
    server = Server()
    for line in sys.stdin:
        try:
            response = {"ok":True,"data":server.handle(json.loads(line))}
        except Exception as error:
            response = {"ok":False,"error":repr(error)}
        print(json.dumps(response,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
