"""Evaluator-only interventions. World metadata is never passed to the learner."""
from itertools import product
import json
import sys
import time
import numpy as np


class World:
    def __init__(self,family,seed):
        self.family=family
        self.seed=seed
        r=self.rng(1)
        self.rot=np.linalg.qr(r.normal(size=(2,2)))[0]
        self.sign=1 if r.random()>.5 else -1
        self.style=seed%2
        self.force=np.array([[-.33,.13],[0.,-.22],[.35,.14]])@self.rot
        self.shocks=np.array([[-.13,.07],[0,0],[.13,-.07]])

    def rng(self,*i):
        return np.random.default_rng(np.random.SeedSequence([self.seed,*i]))

    def base(self,x,a):
        u,v=np.asarray(x)@self.rot
        if self.style:
            h=np.tanh(2.8*u+.27*a)
            j=np.sin(3.1*v-.48*a)
        else:
            h=np.sin(2.6*u+.17*a)
            j=np.tanh(3.2*v-.48*a)
        return np.array([.67*h+.37*h*j+.12*(a-1),.55*j-.25*h*j])

    def truth(self,x,a,phase):
        u,v=np.asarray(x)@self.rot
        q=self.base(x,a)
        if self.family=="RETURN" and phase in ("B","C"):
            q[0]=-.73*q[0]+.12*v
        if phase!="D":
            return q
        if self.family in ("DISTINGUISH","NOISE") and a==2:
            q[0]+=.78*self.sign*np.tanh(4*(u-.17))
        if self.family=="BRANCH":
            if a==0 and abs(u)<.32:
                q[0]+=.73*self.sign
            if a==(2 if self.sign==1 else 1):
                q[0]+=.85*np.tanh(3*v)
        if self.family=="PARTIAL" and a!=0:
            q[0]=-.62*q[0]+.43*v
        if self.family=="TRANSFER":
            q[0]=.64*q[0]+.77*q[1]*(a-1)+.35*q[1]**2
        if self.family=="FALSE_TRANSFER":
            q[0]=.48*np.sin(3.7*u*v+.7*a)+.28*np.tanh(3*u)
        if self.family=="NONIDENT":
            q[0]+= .18*(a-1)
        return q

    def noise(self,x,a,phase):
        u,v=np.asarray(x)@self.rot
        if phase=="D" and self.family=="NOISE" and abs(v)>.42:
            return np.array([.80,.42])
        if self.family=="NONIDENT" and a!=2:
            return np.array([.64,.23])
        return np.array([.065,.055])

    def observation(self,x,a,phase,rng):
        sig=self.noise(x,a,phase)
        if self.family=="NONIDENT" and a!=2:
            latent=self.sign*rng.choice([-1.,1.])
            return self.truth(x,a,phase)+latent*sig
        return self.truth(x,a,phase)+rng.normal(0,sig)

    def step(self,x,a,shock):
        return np.clip(.68*np.asarray(x)+self.force[a]+.09*np.sin(2*np.asarray(x))+shock,-1.25,1.25)

    def row(self,x,a,phase,rng):
        return {"x":np.asarray(x).tolist(),"a":int(a),"y":self.observation(x,a,phase,rng).tolist(),
                "x_next":self.step(x,a,self.shocks[int(rng.integers(3))]).tolist()}

    def warm(self,stage,n):
        k={"A":30,"B":31,"C":32}[stage]
        r=self.rng(k)
        rows=[]
        while len(rows)<n:
            x=r.uniform(-1,1,2)
            a=int(r.integers(3))
            if stage=="A" and (x[0]>.44 or a==2):
                continue
            if stage=="B" and x[0]<-.44:
                continue
            rows.append(self.row(x,a,stage,r))
        return rows

    def menu(self):
        rng=self.rng(87)
        # Every station supports all primitive actions, with resets paid by each query.
        x=rng.uniform(-1.,1.,(15,2))
        return [{"id":i*3+a,"x":v.tolist(),"a":a} for i,v in enumerate(x) for a in range(3)]

    def hold(self,n):
        rng=self.rng(92)
        xs=rng.uniform(-1.1,1.1,(n,2))
        return [{"x":v.tolist(),"a":i%3} for i,v in enumerate(xs)]

    def goal(self,i):
        g=self.rng(138,i)
        return g.uniform(-.85,.85,2),float(g.choice([-.55,-.2,.2,.55])),g.integers(3,size=3).tolist()

    def actual_cost(self,x,a,target,goal,t):
        y=self.observation(x,a,"D",self.rng(419,goal,t,a))
        return float((y[0]-target)**2+.02*(a!=1)), y.tolist()

    def feasible_act(self,x,target,h):
        costs=[]
        for a in range(3):
            local=(self.truth(x,a,"D")[0]-target)**2+self.noise(x,a,"D")[0]**2+.02*(a!=1)
            child=0. if h==1 else np.mean([self.feasible_act(self.step(x,a,z),target,h-1)[0] for z in self.shocks])
            costs.append(local+child)
        a=int(np.argmin(costs))
        return float(costs[a]),a

    def oracles(self,i):
        x,target,noise=self.goal(i)
        def actual(seq):
            cur=x
            t=0.
            for j,a in enumerate(seq):
                t+=self.actual_cost(cur,a,target,i,j)[0]
                cur=self.step(cur,a,self.shocks[noise[j]])
            return t
        cur=x
        valid=[]
        for j in range(3):
            _,a=self.feasible_act(cur,target,3-j)
            valid.append(a)
            cur=self.step(cur,a,self.shocks[noise[j]])
        return actual(valid),min(actual(seq) for seq in product(range(3),repeat=3))


class Server:
    def __init__(self):
        self.active={}
        self.oracles={}
        self.holdout=[]
        self.counts={"purchased_queries":0,"calibration":0,"actions":0}

    def dispatch(self,r):
        op=r["op"]
        if op=="open":
            self.world=World(r["family"],r["seed"])
            return {"observations":2,"actions":[0,1,2],"outputs":2}
        w=self.world
        if op=="warm":
            return {"rows":w.warm(r["stage"],r["n"])}
        if op=="calibration":
            cells=w.menu()[::5][:r["n"]]
            rows=[]
            for v in cells:
                for j in range(r["repeats"]):
                    obs=w.row(v["x"],v["a"],"D",w.rng(231,v["id"],j))
                    rows.append(obs|{"id":v["id"],"repeat":j})
            self.counts["calibration"]+=len(rows)
            return {"rows":rows}
        if op=="menu":
            return {"conditions":w.menu(),"reset_cost":1}
        if op=="query":
            v=w.menu()[r["id"]]
            self.counts["purchased_queries"]+=1
            return {"observation":w.row(v["x"],v["a"],"D",w.rng(393,v["id"],r["repeat"])),
                    "id":v["id"],"repeat":r["repeat"],"reset_cost":1}
        if op=="hold":
            self.holdout=w.hold(r["n"])
            return {"inputs":self.holdout}
        if op=="score":
            p=np.asarray(r["predict"])
            truth=np.asarray([w.truth(s["x"],s["a"],"D") for s in self.holdout])
            noise=np.asarray([w.noise(s["x"],s["a"],"D") for s in self.holdout])
            observations=np.asarray([w.observation(s["x"],s["a"],"D",w.rng(521,i)) for i,s in enumerate(self.holdout)])
            assert p.shape==truth.shape
            sq=(p-truth)**2
            mask=np.asarray([s["a"]!=2 and w.family=="NONIDENT" for s in self.holdout])
            ans={"mse":float(sq.mean()),"per_output":sq.mean(0).tolist(),
                 "observed_mse":float(((p-observations)**2).mean()),
                 "structural_nonident_count":int(mask.sum()),
                 "true_noise_by_output":noise.mean(0).tolist()}
            if "mean_sd" in r:
                ms=np.asarray(r["mean_sd"]); os=np.asarray(r["observation_sd"])
                ans["plug_in_mean_interval90"]=(abs(p-truth)<1.645*ms).mean(0).tolist()
                ans["observation_interval90"]=(abs(p-observations)<1.645*os).mean(0).tolist()
            return ans
        if op=="audit_design":
            checks=w.hold(180)
            delta=[float(np.linalg.norm(w.truth(x["x"],x["a"],"D")-
                  w.truth(x["x"],x["a"],"C"))) for x in checks]
            return {"mean_relation_delta":float(np.mean(delta)),"fraction_delta_gt_0_15":float(np.mean(np.array(delta)>.15)),
                    "available_reset_conditions":45,"nonident_distribution_symmetric":w.family=="NONIDENT",
                    "mechanism":w.style}
        if op=="goal_start":
            x,target,shocks=w.goal(r["i"])
            self.active[r["id"]]=[x,target,shocks,r["i"],0,0.]
            return {"x":x.tolist(),"target":target}
        if op=="act":
            x,target,shocks,i,t,total=self.active[r["id"]]
            a=r["a"]
            cost,y=w.actual_cost(x,a,target,i,t)
            nx=w.step(x,a,w.shocks[shocks[t]])
            self.active[r["id"]]=[nx,target,shocks,i,t+1,total+cost]
            self.counts["actions"]+=1
            return {"x":nx.tolist(),"y":y,"cost":cost}
        if op=="goal_end":
            x,target,shocks,i,t,cost=self.active.pop(r["id"])
            assert t==3
            if i not in self.oracles:
                self.oracles[i]=w.oracles(i)
            feas,clair=self.oracles[i]
            return {"cost":cost,"success":cost/3<=.28,"info_regret":cost-feas,
                    "clairvoyant_regret":cost-clair,"info_policy_cost":feas,"clairvoyant_cost":clair}
        if op=="cost":
            return self.counts|{"evaluator_cpu_s":time.process_time()}
        raise ValueError(op)


def main():
    server=Server()
    for line in sys.stdin:
        try:
            ans={"ok":True,"data":server.dispatch(json.loads(line))}
        except Exception as e:
            ans={"ok":False,"error":repr(e)}
        print(json.dumps(ans,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
