"""Trained scalar predictive state and matched exploration controls."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from wdg01a.common import check,digest,encode

POLICIES=("greedy_info","random","cyclic","variance_ucb","reward_ucb","info_blocked")
LAGS=(1,2,4,8,11)
ACTIONS=4


def labels(rows):
    return np.array([r["guess"]*(1 if r["won"] else -1) for r in rows],dtype=float)


def matrix(rows,lag=11):
    return np.asarray([r["seq"][-lag:] for r in rows],dtype=float).reshape(len(rows),lag*2)


def probability(y):
    return np.clip(.5+.48*y,.01,.99)


def solve(x,y,ridge=1.9):
    z=np.column_stack((np.ones(len(x)),x))
    p=np.full(z.shape[1],ridge)
    p[0]=1.15
    inverse=np.linalg.solve(z.T@z+np.diag(p),z.T)
    w=inverse@y
    lever=np.sum(z*inverse.T,axis=1)
    loo=(z@w-lever*y)/(1-lever)
    return w,loo


class Agent:
    def __init__(self,seed):
        self.seed=seed
        self.rng=np.random.default_rng(seed)
        self.warm=[]
        self.data={a:[] for a in POLICIES}
        self.update_trace=[]
        self.rounds=0

    def restore_key(self):
        return digest(self.state())

    def state(self):
        return json.loads(encode({"seed":self.seed,"rng":self.rng.bit_generator.state,"warm":self.warm,
                      "data":self.data,"update_trace":self.update_trace,"rounds":self.rounds}))

    @classmethod
    def restore(cls,stamp):
        raw=Path("/state/input.json").read_bytes()
        check(sha256(raw).hexdigest()==stamp,"checkpoint hash mismatch")
        previous=json.loads(raw)
        obj=cls(previous["seed"])
        obj.rng.bit_generator.state=previous["rng"]
        obj.warm=previous["warm"]
        obj.data=previous["data"]
        obj.update_trace=previous["update_trace"]
        obj.rounds=previous["rounds"]
        check(set(obj.data)==set(POLICIES) and obj.state()==previous,"checkpoint schema")
        return obj

    def history(self,policy):
        return self.warm+self.data[policy]

    def update(self,packets,warm=False):
        ordered=("warm",) if warm else POLICIES
        check(set(packets)==set(ordered),"update branches")
        if warm:
            check(len(self.warm)+len(packets["warm"])<=36,"warm budget")
            self.warm.extend(packets["warm"])
        else:
            for a in POLICIES:
                check(len(self.data[a])+len(packets[a])<=24,"experience budget")
                self.data[a].extend(packets[a])
            self.rounds+=1
        summary={name:digest(packets[name]) for name in ordered}
        self.update_trace.append(summary)
        return {"batches":len(self.update_trace),"hashes":summary,"digest":self.restore_key()}

    def choose(self,policy,prefix,when):
        records=self.history(policy)
        stats=[]
        for a in range(ACTIONS):
            part=[r for r in records if r["probe"]==a]
            subset=[i for i,r in enumerate(part) if r["seq"][5][1]==prefix[-1][1]]
            prior=np.array([r["seq"][:6] for r in part]).reshape(len(part),12)
            data=matrix(part)
            y=labels(part)
            _,post=solve(data,y)
            _,pre=solve(prior,y)
            if not subset:
                subset=list(range(len(part)))
            n=len(subset)
            error=(probability(post[subset])-(y[subset]+1)/2)**2
            ref=(probability(pre[subset])-(y[subset]+1)/2)**2
            var=float(np.mean(data[subset,12:].var(axis=0)))
            win=float(np.mean([part[i]["won"] for i in subset]))
            bonus=.05/np.sqrt(n)
            sc={"greedy_info":float(np.mean(ref-error)+bonus),"variance_ucb":float(var*.55+bonus),
                "reward_ucb":float(win+bonus),"info_blocked":float(bonus)}
            stats.append({"probe":a,"empirical_info_gain":float(np.mean(ref-error)),
                          "response_var":var,"terminal_win":win,"conditional_n":n,"scores":sc})
        if policy=="random":
            arm=int(self.rng.integers(ACTIONS))
        elif policy=="cyclic":
            arm=when%ACTIONS
        else:
            arm=max(range(ACTIONS),key=lambda a:(stats[a]["scores"][policy],-a))
        return {"action":arm,"statistics":stats}

    def proposals(self,prefixes,indices):
        return {p:[self.choose(p,x,i) for x,i in zip(prefixes,indices,strict=True)] for p in POLICIES}

    def common_feature(self,x):
        rng=np.random.default_rng(self.seed+31)
        w=rng.normal(0,.43,(22,60))
        b=rng.uniform(-np.pi,np.pi,60)
        return np.column_stack((x,x*x*.65,np.cos(x@w+b)*.48))

    def temporal_state(self,w,seq,ablate=None):
        x=np.asarray(seq,dtype=float)
        if ablate=="replace":
            x=np.concatenate((x[:6],np.roll(x[6:],2,axis=0)),axis=0)
        if ablate=="block":
            x=x.copy()
            x[:10]=0.
        increments=np.sum(w[1:].reshape(11,2)*x,axis=1)
        return (np.cumsum(increments)+w[0]).tolist()

    def predictions(self,policy,rows,full=False):
        baseline=self.history(policy)
        out=[]
        for row in rows:
            seq=row["seq"]
            fit=[r for r in baseline if r["probe"]==row["probe"]]
            y=labels(fit)
            w,_=solve(matrix(fit),y)
            state=self.temporal_state(w,seq)
            prediction=float(probability(state[-1]))
            entry={"p":prediction,"guess":1 if prediction>=.5 else -1}
            if full:
                state_replaced=self.temporal_state(w,seq,"replace")
                state_blocked=self.temporal_state(w,seq,"block")
                p_replaced=float(probability(state_replaced[-1]))
                p_blocked=float(probability(state_blocked[-1]))
                same=self.temporal_state(w,seq)
                check(same==state,"immutable restoration")
                rff,_=solve(self.common_feature(matrix(fit)),y,2.7)
                x=self.common_feature(matrix([row]))
                common=float(probability(rff[0]+(x@rff[1:])[0]))
                lag={}
                for k in LAGS:
                    w2,_=solve(matrix(fit,k),y)
                    lag[str(k)]=float(probability(w2[0]+(matrix([row],k)@w2[1:])[0]))
                entry.update(state=state,state_weights=w.tolist(),blocked=p_blocked,content_replaced=p_replaced,
                             restored=float(probability(same[-1])),common=common,lag=lag)
            out.append(entry)
        return out
