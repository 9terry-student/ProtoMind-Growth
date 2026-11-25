"""Selective edits to an experience-fitted dense transition, with matched comparators."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from wdg01a.common import check, digest
from wdg_c14.learner import fit, predict

PATHS = ((0, 1), (1, 0), (0, 2), (1, 2), (2, 0))
BASELINES = ("held", "mean", "local_rff", "dense", "replay")
ARMS = (*BASELINES, "selective", "blocked", "wrong", "sham", "restored")
NORMALS = tuple([tuple(row) for row in np.eye(4)] + [
    tuple(float(i == a)+s*float(i == b) for i in range(4))
    for a,b in combinations(range(4),2) for s in (-1,1)])
SCOPE_CANDIDATES = tuple((p, j, a, cut, sign) for p in range(4) for j in range(4)
                         for a in range(len(NORMALS)) for cut in (-.4,0.,.4) for sign in (-1,1))
PRIMITIVES = tuple((a,j) for a in range(3) for j in range(4))


def matrix(rows):
    return np.array([r["start"] for r in rows]), np.array([r["end"] for r in rows])


def split(rows, length):
    count = {}
    train, valid = [], []
    for row in rows:
        p = tuple(row["path"])
        n = count.get(p,0)
        (train if n<length else valid).append(row)
        count[p] = n+1
    return train, valid


def mask(x, path_ids, scope):
    p, _, a, cut, sign = scope
    return (path_ids == p) & (sign*(x @ NORMALS[a]) > cut)


def mse(a, b):
    return float(np.mean((a-b)**2))


def roll(x, path_ids, weights):
    out = np.empty_like(x)
    for i, (a,b) in enumerate(PATHS):
        match = path_ids == i
        out[match] = predict(predict(x[match], weights[a]), weights[b])
    return out


def path_ids(rows):
    return np.array([PATHS.index(tuple(r["path"])) for r in rows])


class Agent:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.freq = self.rng.normal(0, 1., (4,32)).tolist()
        self.phase = self.rng.uniform(0, 2*np.pi, 32).tolist()
        self.source = []
        self.singles = []
        self.pairs = []
        self.old = []
        self.edits = {}
        self.models = {}
        self.revision = 0

    def state(self):
        return {k:v for k,v in vars(self).items() if k!="rng"} | {"rng":self.rng.bit_generator.state}

    @classmethod
    def restore(cls, stamp):
        data = json.loads(Path("/state/input.json").read_bytes())
        check(digest(data)==stamp,"checkpoint hash mismatch")
        obj = cls(0)
        obj.rng.bit_generator.state = data.pop("rng")
        for k,v in data.items():
            setattr(obj,k,v)
        return obj

    def learn(self, rows):
        check(self.revision==0 and len(rows)==96 and all(len(r["path"])==1 for r in rows),"source")
        self.source = rows
        self.old = [fit(*matrix([r for r in rows if r["path"] == [a]]), .025).tolist() for a in range(3)]
        self.revision = 1
        return digest(self.state())

    def features(self, x, ids):
        z = np.column_stack((x, np.cos(x @ self.freq + self.phase)*.25))
        return (np.eye(len(PATHS))[ids,:,None] * z[:,None,:]).reshape(len(x),-1)

    def weights(self, rows, retained, reg):
        result = []
        for a in range(3):
            x,y = matrix([r for r in rows if r["path"]==[a]])
            if retained:
                old_x,old_y = matrix([r for r in self.source if r["path"]==[a]])
                x,y = np.concatenate((x,old_x)), np.concatenate((y,old_y))
            result.append(fit(x,y,reg))
        return result

    def fit_edits(self, train_s, valid_s, x, p, y, vx, vp, vy):
        old = np.array(self.old)
        before_s, after_s = matrix(valid_s)
        action = np.array([r["path"][0] for r in valid_s])
        old_s = np.array([predict(before_s[k:k+1], old[a])[0] for k,a in enumerate(action)])
        old_p = roll(vx,vp,old)
        scores = {"keep": 0.}
        choices = {"keep":{"kind":"keep"}}
        for a,j in PRIMITIVES:
            s,t = matrix([r for r in train_s if r["path"]==[a]])
            w = fit(s,t[:,j]-predict(s,old[a])[:,j], .38)
            mod = old.copy()
            mod[a,:,j] += w
            single = old_s.copy()
            keep = action == a
            single[keep,j] += predict(before_s[keep],w)
            gs = mse(old_s,after_s)-mse(single,after_s)
            gp = mse(old_p,vy)-mse(roll(vx,vp,mod),vy)
            key = f"p{a}:{j}"
            scores[key] = (.50*gs+.50*gp-.0045) if gs>.003 else -.0045
            choices[key] = {"kind":"primitive","target":[a,j],"delta":w.tolist(),"single_gain":gs,"pair_gain":gp}
        resid = y-roll(x,p,old)
        for i in self.rng.permutation(len(SCOPE_CANDIDATES)).tolist():
            spec = SCOPE_CANDIDATES[i]
            train, test = mask(x,p,spec), mask(vx,vp,spec)
            if train.sum()<3 or test.sum()<2:
                continue
            channel = spec[1]
            w = float(np.mean(resid[train,channel]))
            revised = old_p.copy()
            revised[test,channel] += w
            gain = mse(old_p,vy)-mse(revised,vy)
            key = f"s{i}"
            scores[key] = .50*gain-.0055
            choices[key] = {"kind":"scoped","target":list(spec),"delta":w,"pair_gain":gain,
                            "training_support":int(train.sum()),"validation_support":int(test.sum())}
        key = max(scores,key=scores.__getitem__)
        return choices[key] | {"selected":key,"candidate_order":list(scores),"scores":scores}

    def update(self, singles, pairs):
        check(self.revision==1 and len(singles)==36 and len(pairs)==64,"diagnostic budget")
        self.singles,self.pairs = singles,pairs
        st,sv = split(singles,8)
        pt,pv = split(pairs,10)
        check((len(st),len(sv),len(pt),len(pv))==(24,12,40,24),"diagnostic split")
        x,y = matrix(pt)
        vx,vy = matrix(pv)
        p,vp = path_ids(pt),path_ids(pv)
        self.edits = self.fit_edits(st,sv,x,p,y,vx,vp,vy)
        residual = y-roll(x,p,self.old)
        self.models["mean"] = [(.8*residual[p==k].mean(axis=0)).tolist() for k in range(4)] + [[0.]*4]
        for name in ("local_rff","dense","replay"):
            best = None
            for reg in (.04,.34,1.7):
                w = self.old if name=="local_rff" else self.weights(st,name=="replay",reg)
                patch = fit(self.features(x,p),y-roll(x,p,w),reg)
                loss = mse(roll(vx,vp,w)+predict(self.features(vx,vp),patch),vy)
                if best is None or loss<best["validation_mse"]:
                    best = {"transition":np.array(w).tolist(),"patch":patch.tolist(),
                            "validation_mse":loss,"regularizer":reg}
            self.models[name] = best
        self.revision = 2
        return digest(self.state()),self.edits

    def query(self,x,ids,arm):
        if arm in ("held","blocked"):
            return roll(x,ids,self.old)
        if arm == "mean":
            return roll(x,ids,self.old) + np.array(self.models["mean"])[ids]
        if arm in self.models:
            m = self.models[arm]
            return roll(x,ids,m["transition"])+predict(self.features(x,ids),m["patch"])
        e = self.edits
        if e["kind"] == "primitive":
            a,j = e["target"]
            if arm=="wrong":
                j = (j+1)%4
            w = np.array(self.old)
            w[a,:,j] += e["delta"]
            return roll(x,ids,w)
        out = roll(x,ids,self.old)
        if e["kind"]=="scoped":
            target = e["target"].copy()
            if arm=="wrong":
                target[-1] *= -1
            out[mask(x,ids,target),target[1]] += e["delta"]
        return out

    def prior(self, starts, paths):
        return [self.query(np.array([x]),np.array([PATHS.index(tuple(p))]),"held")[0].tolist()
                if len(p)==2 else predict(np.array([x]),self.old[p[0]])[0].tolist()
                for x,p in zip(starts,paths,strict=True)]

    def forecast(self, starts, goals, phase):
        x,y = np.asarray(starts), np.asarray(goals)
        xx = np.repeat(x,len(PATHS),axis=0)
        ids = np.tile(np.arange(len(PATHS)),len(x))
        arms = ARMS if phase=="after" else ("held",)
        forecasts = {}
        for arm in arms:
            z = self.query(xx,ids,arm)
            if arm == "sham":
                z[ids == len(PATHS), 0] += .5
            z = z.reshape(len(x),len(PATHS),4)
            forecasts[arm] = {"terminal":z.tolist(),"decision":((z-y[:,None,:])**2).mean(axis=2).argmin(axis=1).tolist()}
        return forecasts
