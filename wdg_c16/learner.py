"""Learn a sensor correspondence using independent intervention trajectories and operators."""
import json
from pathlib import Path

import numpy as np

from wdg01a.common import check, digest
from wdg_c14.learner import fit, predict


PATHS = ((0, 1), (1, 3), (2, 0), (3, 2))
ARMS = ("dense","rff","align","aligned_replay","relation","validated","blocked","wrong","sham","restored")
BASES = ARMS[:4]


def arr(rows):
    return (np.array([r["start"] for r in rows]),np.array([r["end"] for r in rows]))


def per_action(rows,a):
    return arr([r for r in rows if r["action"]==a])


def aff(x):
    return np.column_stack((np.ones(len(x)),x))


def guard_map(m):
    u,s,v = np.linalg.svd(m[1:])
    return np.vstack((m[0],(u * np.maximum(s,.18)) @ v))


def probes_to_rows(traces):
    return [{"action":a,"start":x,"end":y} for a,t in enumerate(traces) for x,y in zip(t,t[1:])]


def anchors(traces):
    return np.array([np.mean(t[-2:],axis=0) for t in traces])


def refine_map(donor, zs, zt, rows, prior):
    lhs, rhs = [], []
    for i in range(4):
        for j in range(3):
            lhs.append(np.outer(aff(zt)[i],np.eye(3)[j]).ravel())
            rhs.append(zs[i,j])
    for row in rows:
        w = np.asarray(donor[row["action"]])
        x,y = aff(np.array([row["start"],row["end"]]))
        for j in range(3):
            lhs.append(.45*(np.outer(y,np.eye(3)[j])-np.outer(x,w[1:,j])).ravel())
            rhs.append(.45*w[0,j])
    mat = np.array(lhs)
    pen = .02*np.eye(12)
    return guard_map(np.linalg.solve(mat.T@mat+pen, mat.T@rhs+pen@prior.ravel()).reshape(4,3))


def source_apply(x, op, m):
    y = predict(predict(x,m),op)
    return (y-m[0]) @ np.linalg.inv(m[1:])


def errors(pred,y):
    return float(np.mean((pred-y)**2))


class Agent:
    def __init__(self,seed):
        self.rng = np.random.default_rng(seed)
        self.source = []
        self.source_probes = []
        self.donor = []
        self.extra = []
        self.stages = {}
        self.freq = None
        self.phase = None
        self.revision = 0

    def state(self):
        return {k:v for k,v in vars(self).items() if k!="rng"} | {"rng":self.rng.bit_generator.state}

    @classmethod
    def restore(cls,stamp):
        data = json.loads(Path("/state/input.json").read_bytes())
        check(digest(data)==stamp,"checkpoint hash mismatch")
        obj = cls(0)
        obj.rng.bit_generator.state = data.pop("rng")
        for k,v in data.items():
            setattr(obj,k,v)
        return obj

    def learn(self,rows,probes):
        check(self.revision==0 and len(rows)==80 and len(probes)==4 and all(len(x)==7 for x in probes),"source budget")
        self.source,self.source_probes = rows,probes
        self.donor = [fit(*per_action(rows,a),.035).tolist() for a in range(5)]
        self.revision = 1
        return digest(self.state())

    def rff(self,x):
        z = np.cos(x @ self.freq + self.phase)*.32
        return np.column_stack((x,z))

    def adapt(self,probes,rows,validation,stage):
        check((self.revision,stage,len(rows)) in ((1,"few",12),(2,"more",20)) and
              len(validation)==12 and len(probes)==4 and all(len(x)==7 for x in probes),"target budget")
        if self.revision==1:
            self.freq = self.rng.normal(0,1.2,(3,28)).tolist()
            self.phase = self.rng.uniform(0,2*np.pi,28).tolist()
        self.extra.extend(rows)
        data = probes_to_rows(probes)+self.extra
        zs,zt = anchors(self.source_probes),anchors(probes)
        direct = guard_map(fit(zt,zs,.018))
        joint = refine_map(self.donor,zs,zt,data,direct)
        outcome = {"map_direct":direct.tolist(),"map_relation":joint.tolist(),"dense":[],"rff":[],
                   "align":[],"relation":[],"aligned_replay":[],
                   "source_sha":digest(self.donor),"records":data,"validation":validation,
                   "candidate_order":["dense","relation"]}
        for a in range(4):
            x,y = per_action(data,a)
            sx,sy = per_action(self.source,a)
            v = np.linalg.inv(direct[1:])
            sx,sy = (sx-direct[0])@v,(sy-direct[0])@v
            outcome["aligned_replay"].append(fit(np.vstack((x,sx)),np.vstack((y,sy)),.24).tolist())
            outcome["dense"].append(fit(x,y,.16).tolist())
            outcome["rff"].append(fit(self.rff(x),y,.28).tolist())
            for k,m in (("align",direct),("relation",joint)):
                prior = source_apply(x,self.donor[a],m)
                outcome[k].append(fit(x,y-prior,1.7).tolist())
        self.stages[stage] = outcome
        residual = {}
        for arm in outcome["candidate_order"]:
            loss = []
            for a in range(4):
                x,y = per_action(validation,a)
                loss.append(errors(self.step(x,a,arm,stage),y))
            residual[arm] = float(np.mean(loss))
        outcome["validation_mse"] = residual
        outcome["use_transfer"] = residual["dense"]-residual["relation"]>=.004
        self.revision += 1
        return {"stamp":digest(self.state()),"source_sha":outcome["source_sha"],
                "use_transfer":outcome["use_transfer"],"validation_mse":residual}

    def step(self,x,a,arm,stage):
        if arm=="persistence":
            return x
        if arm in ("raw_source","archive"):
            return predict(x,self.donor[a])
        s = self.stages[stage]
        if arm=="validated":
            arm = "relation" if s["use_transfer"] else "dense"
        if arm in ("dense","aligned_replay","rff"):
            xx = self.rff(x) if arm=="rff" else x
            return predict(xx,s[arm][a])
        route = "align" if arm=="align" else "relation"
        residual = predict(x,s[route][a])
        if arm=="blocked":
            return x+residual
        edit = (a+1)%4 if arm=="wrong" else a
        donor = self.donor if arm!="sham" else self.donor[:4]+[self.donor[0]]
        m = np.array(s["map_direct" if arm=="align" else "map_relation"])
        return source_apply(x,donor[edit],m)+residual

    def forecast(self,starts,goals,stage):
        x,y = np.array(starts),np.array(goals)
        arms = ("raw_source","persistence") if stage=="zero" else ("archive",) if stage=="archive" else ARMS
        out = {}
        for arm in arms:
            predictions = np.stack([self.step(self.step(x,a,arm,stage),b,arm,stage) for a,b in PATHS],axis=1)
            costs = ((predictions-y[:,None,:])**2).mean(axis=2)
            out[arm] = {"terminal":predictions.tolist(),"decision":costs.argmin(axis=1).tolist()}
        return out
