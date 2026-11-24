
"""Scoped rescue, controlled content interventions, and matched-fit baselines."""
from itertools import combinations
from math import comb

import numpy as np
from wdg01a.common import check,digest

FEATURES=(6,7)


def fit(x,y,penalty):
    return np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]),x.T@y).tolist()


def basis(obs):
    x=np.asarray(obs)
    u,v,p,q,t,j,_,_=x.T
    return np.column_stack((0*u+1,x,u*v,p*q,t*j,j*u,np.sin(3*u),np.sin(3*p)))


class ScopeLearner:
    def __init__(self,seed):
        self.seed=seed
        self.rows=[]
        self.versions=[]
        self.pending=None
        self.events=[]

    def fit_local(self,rows):
        x,y=zip(*rows,strict=True)
        return {"type":"leaf","weights":fit(basis(x),np.asarray(y),.35)}

    def init(self,rows):
        check(not self.rows and len(rows)==96,"bad anchor")
        self.versions.append(self.fit_local(rows))
        self.rows=list(rows)

    @staticmethod
    def mask(xs,rule):
        if not rule:
            return np.ones(len(xs),dtype=bool)
        return np.all([(xs[:,k]>=0)==value for k,value in rule],axis=0)

    def evaluate(self,node,xs,alter_content=False):
        if node["type"]=="leaf":
            x=np.roll(xs,2,axis=1) if alter_content else xs
            return basis(x)@np.asarray(node["weights"]),np.zeros(len(xs),dtype=int)
        mask=self.mask(xs,node["rule"])
        fresh,_=self.evaluate(node["local"],xs,alter_content)
        old,_=self.evaluate(self.versions[node["parent"]],xs,alter_content)
        return np.where(mask[:,None],old,fresh), np.where(mask,node["parent"]+1,0)

    def propose(self,rows):
        check(self.pending is None and len(self.events)<2 and len(rows)==36,"phase contract")
        x,y=zip(*rows,strict=True)
        x,y=np.asarray(x),np.asarray(y)
        fresh=self.fit_local(rows)
        options=[]
        rules=[[]]+[[[i,b]] for i in FEATURES for b in (False,True)]
        rules += [[[i,s],[j,t]] for i,j in combinations(FEATURES,2) for s in (False,True) for t in (False,True)]
        for parent in range(len(self.versions)):
            for rule in rules:
                m=self.mask(x,rule)
                if m.sum()<6:
                    continue
                mixed={"type":"scope","parent":parent,"rule":rule,"local":fresh}
                v,_=self.evaluate(mixed,x)
                score=float(((v-y)**2).mean())+.003*len(rule)
                options.append((score,-int(m.sum()),parent,rule,mixed))
        chosen=min(options,key=lambda p:p[:4])[-1] if options else fresh
        self.pending={"chosen":chosen,"fresh":fresh,"fit_sha":digest(rows),"fit_reward_rows":len(rows)}
        self.rows.extend(rows)
        return {"chosen":chosen,"options_compared":len(options),"fit_sha":self.pending["fit_sha"]}

    def validation(self,obs):
        check(self.pending and "forecast" not in self.pending and len(obs)==32,"one look only")
        x=np.asarray(obs)
        pred={k:self.evaluate(self.pending[k],x)[0].tolist() for k in ("chosen","fresh")}
        forecast={"obs_sha":digest(obs),"preds":pred}
        self.pending["forecast"]=digest(forecast)
        return forecast

    def decide(self,obs,pred,outcomes):
        check(self.pending and len(obs)==len(outcomes)==32,"verification count")
        check(digest(pred)==self.pending["forecast"] and pred["obs_sha"]==digest(obs),"unsealed")
        y=np.asarray(outcomes)
        best,base=(np.asarray(pred["preds"][k]) for k in ("chosen","fresh"))
        ours,theirs=best.argmax(axis=1),base.argmax(axis=1)
        i=np.arange(len(y))
        wins=int((y[i,ours]>y[i,theirs]).sum())
        discord=int((ours!=theirs).sum())
        p=sum(comb(discord,j) for j in range(wins,discord+1))/2**discord
        gain=float((y[i,ours]-y[i,theirs]).mean())
        mse=float(((y-base)**2).mean()-((y-best)**2).mean())
        # Independent held-out functional gate; a replay-equivalent duplicate has no advantage.
        approved=bool(self.pending["chosen"]["type"]=="scope" and gain>=.04 and mse>=.01 and p<=.025)
        # F2-like whole version comparator has no scoped routing or old-content modification.
        self.whole=self.versions[0] if float(((y-self.evaluate(self.versions[0],np.asarray(obs))[0])**2).mean()
                                            -((y-base)**2).mean())<=-.015 else self.pending["fresh"]
        adopted=self.pending["chosen"] if approved else self.pending["fresh"]
        event={**self.pending,"independent_sha":digest([obs,outcomes]),"approved":approved,
               "mse_gain":mse,"reward_gain":gain,"wins":wins,"discord":discord,"p_value":p}
        self.events.append(event)
        self.versions.append(adopted)
        self.rows.extend([[x,y] for x,y in zip(obs,outcomes,strict=True)])
        self.pending=None
        return event

    def rff(self,x):
        z=np.asarray(x)
        g=np.random.default_rng(self.seed)
        f=np.cos(z@g.normal(0,1.3,(z.shape[1],64))+g.uniform(-np.pi,np.pi,64))/4
        side=z[:,6:]
        return np.column_stack((basis(z),f,basis(z)*side[:,0,None],basis(z)*side[:,1,None]))

    def predict(self,obs):
        x=np.asarray(obs)
        v=self.versions[-1]
        y,route=self.evaluate(v,x)
        if v["type"]=="scope":
            a,_=self.evaluate(self.versions[v["parent"]],x,True)
            b,_=self.evaluate(v["local"],x)
            altered=np.where((route!=0)[:,None],a,b)
            unconditional,_=self.evaluate(self.versions[v["parent"]],x)
        else:
            altered=y.copy()
            unconditional=y.copy()
        local=self.events[-1]["fresh"] if self.events else self.versions[0]
        rx,ry=zip(*self.rows,strict=True)
        replay_w=fit(self.rff(rx),np.asarray(ry),.35)
        out={"f3":y.tolist(),"content_shuffle":altered.tolist(),"route_block":unconditional.tolist(),
             "discard":self.evaluate(local,x)[0].tolist(),"frozen":self.evaluate(self.versions[0],x)[0].tolist(),
             "f2_whole_proxy":self.evaluate(getattr(self,"whole",local),x)[0].tolist(),
             "full_replay":(self.rff(x)@np.asarray(replay_w)).tolist()}
        return {"values":out,"routes":route.tolist()}

    def state(self):
        return {"seed":self.seed,"rows":self.rows,"versions":self.versions,"events":self.events,"pending":self.pending,
                "whole":getattr(self,"whole",None),"revision":len(self.rows),
                "replay_weights":fit(self.rff([r[0] for r in self.rows]),np.asarray([r[1] for r in self.rows]),.35)}

    @classmethod
    def restore(cls,s):
        m=cls(s["seed"])
        for k in ("rows","versions","events","pending","whole"):
            setattr(m,k,s[k])
        check(m.state()==s,"restore mismatch")
        return m
