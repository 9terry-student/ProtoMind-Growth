"""Dedicated evaluator process. Scoring labels stay inside this process."""
from itertools import product
import json
import sys
import time
import numpy as np
from .world import World


class Server:
    def __init__(self):
        self.hold={}
        self.goals={}
        self.actions=0
        self.asked=0

    def handle(self,r):
        op=r["op"]
        if op=="open":
            self.world=World(r["family"],r["seed"])
            return {"actions":3,"observations":4,"outputs":2}
        w=self.world
        if op=="rows":
            return {"rows":w.generate(r["n"],r["window"],r["key"],r["kind"])}
        if op=="repeats":
            menu=w.menu(r["n"],0)
            rows=[]
            for i,p in enumerate(menu):
                for j in range(r["replicates"]):
                    y=w.y(p["x"],p["a"],0,w.rng(863,i,j))
                    rows.append(p|{"condition":i,"repetition":j,"y":y.tolist()})
            return {"rows":rows}
        if op=="menu":
            return {"inputs":w.menu(r["n"],r["window"])}
        if op=="query":
            p=w.menu(r["n"],r["window"])[r["i"]]
            self.asked+=1
            return w.row(p["x"],p["a"],r["window"],w.rng(518,r["window"],r["i"],r["repeat"]))
        if op=="oracle_change":
            if w.family in ("SHARED","RETURN","DRIFT","CONTEXT","PARTIAL") and r["window"]>=w.cut:
                return {"changed":[0,1]}
            return {"changed":[0] if w.family=="PRIVATE" and r["window"]>=w.cut else []}
        if op=="hold":
            n,window,key=r["n"],r["window"],r["key"]
            rows=w.generate(n,window,r["seed_key"],r["kind"])
            dist=[{"x":z["x"],"a":z["a"]} for z in rows]
            truth=np.asarray([w.truth(z["x"],z["a"],window) for z in rows])
            obs=np.asarray([w.y(z["x"],z["a"],window,w.rng(681,r["seed_key"],i)) for i,z in enumerate(rows)])
            xn=np.asarray([w.next_state(z["x"],z["a"],np.zeros(4)) for z in rows])
            unident=np.asarray([w.unident(z["x"],z["a"]) for z in rows])
            self.hold[key]=(truth,obs,xn,unident)
            return {"rows":dist}
        if op=="score":
            mu,obs,xn,unident=self.hold[r["key"]]
            p,npred=np.asarray(r["p"]),np.asarray(r["xn"])
            sq=(p-mu)**2
            result={"mse":float(sq.mean()),"mse_channels":sq.mean(0).tolist(),
                    "observation_mse":float(((p-obs)**2).mean()),
                    "transition_mse":float(((npred-xn)**2).mean())}
            if "before" in r:
                result["functional_drift"]=((p-np.asarray(r["before"]))**2).mean(0).tolist()
            if "epi" in r:
                e,a=np.asarray(r["epi"]),np.asarray(r["ale"])
                risk=np.max(np.sqrt(a*a+e*e),axis=1)
                held=risk>.55
                fn=lambda x:float(x.mean()) if x.size else None
                order=np.argsort(risk)
                result|={"mean_interval90_by_output":(abs(p-mu)<=1.645*e).mean(0).tolist(),
                         "observation_interval90_by_output":(abs(p-obs)<=1.645*np.sqrt(a*a+e*e)).mean(0).tolist(),
                         "hold_unident":fn(held[unident]),"hold_ident":fn(held[~unident]),
                         "risk_coverage":[{"coverage":c,"mean_mse":float(sq[order[:max(1,int(len(p)*c))]].mean())}
                                          for c in (.25,.5,.75,1)],
                         "noise_mean_by_output":a.mean(0).tolist(),"ensemble_mean_by_output":e.mean(0).tolist()}
            return result
        if op=="goal_start":
            x,t,_=w.goals(r["i"])
            self.goals[r["id"]]=[x,t,r["i"],r["window"],0,0.]
            return {"x":x.tolist(),"target":t}
        if op=="act":
            x,target,i,window,j,c=self.goals[r["id"]]
            _,_,eps=w.goals(i)
            a=r["a"]
            y=w.y(x,a,window,w.rng(791,i,j,a))
            cost=(y[0]-target)**2+.025*(a!=1)
            xn=w.next_state(x,a,eps[j])
            self.goals[r["id"]]=[xn,target,i,window,j+1,c+float(cost)]
            self.actions+=1
            return {"x":xn.tolist(),"y":y.tolist(),"cost":float(cost)}
        if op=="goal_end":
            _,target,i,window,j,c=self.goals.pop(r["id"])
            x,_,eps=w.goals(i)
            def loss(seq):
                cur=x
                total=0.
                for t,a in enumerate(seq):
                    y=w.y(cur,a,window,w.rng(791,i,t,a))
                    total+=(y[0]-target)**2+.025*(a!=1)
                    cur=w.next_state(cur,a,eps[t])
                return total
            oracle=float(min(loss(seq) for seq in product(range(3),repeat=3)))
            return {"cost":c,"success":c/3<=.36,"regret":c-oracle,"oracle_cost":oracle}
        if op=="cpu":
            return {"process_cpu_s":time.process_time(),"actions":self.actions,"queries":self.asked}
        raise ValueError(op)


def main():
    server=Server()
    for line in sys.stdin:
        try:
            response={"ok":True,"data":server.handle(json.loads(line))}
        except Exception as error:
            response={"ok":False,"error":repr(error)}
        print(json.dumps(response,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
