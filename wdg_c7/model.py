
"""Preregistered numeric candidate formation and one-look approval."""
from math import comb

import numpy as np

from wdg01a.common import check, digest

ARMS = ("immediate", "signed", "prospective")
RADIUS = .42


class Learner:
    def __init__(self, seed):
        self.seed = seed
        self.bank = {arm:[] for arm in ARMS}
        self.attempts = []
        self.rows = []
        self.pending = None

    def features(self, rows, rff=False):
        x = np.asarray(rows)
        a,b,_,z = x.T
        phi = np.column_stack((0*a+1,a,b,a*b,a*a,b*b))
        if rff:
            rng = np.random.default_rng(self.seed)
            proj = np.column_stack((a,b,z)) @ rng.normal(0,1.5,(3,32))
            phi = np.column_stack((phi,z[:,None]*phi,np.cos(proj+rng.uniform(0,6.28,32))/4))
        return phi

    def fit(self, rows, rff=False):
        x = self.features([r[0] for r in rows], rff)
        y = np.asarray([r[1] for r in rows])
        return np.linalg.solve(x.T@x+.12*np.eye(x.shape[1]),x.T@y).tolist()

    def initialize(self, rows):
        check(not self.rows and len(rows)==28,"anchor stage mismatch")
        self.rows = rows.copy()
        self.anchor = {"center":float(np.mean([r[0][-1] for r in rows])),
                       "weights":self.fit(rows),"version":"anchor","active":True}
        for arm in ARMS:
            self.bank[arm].append(dict(self.anchor))

    def routed(self, arm, obs, override=False, passive=False):
        versions = [v for v in self.bank[arm] if v["active"]]
        if override and self.pending and self.pending["candidate"]:
            versions.append({**self.pending["candidate"], "active":True})
        cue = np.asarray(obs)[:,2 if passive else 3]
        predictions = []
        routes = []
        phi = self.features(obs)
        for i,c in enumerate(cue):
            v = min(reversed(versions),key=lambda v:abs(v["center"]-c))
            if override and versions[-1]["version"].startswith("candidate") and abs(versions[-1]["center"]-c)<=RADIUS:
                v = versions[-1]
            predictions.append((phi[i]@np.asarray(v["weights"])).tolist())
            routes.append(v["version"])
        return predictions,routes

    def promote(self, arm, candidate):
        versions = self.bank[arm]
        nearest = min((v for v in reversed(versions) if v["active"]),key=lambda v:abs(v["center"]-candidate["center"]))
        replaced = None
        if abs(nearest["center"]-candidate["center"])<=RADIUS:
            nearest["active"] = False
            replaced = nearest["version"]
        versions.append({**candidate,"active":True,"parent":replaced})
        return replaced

    def propose(self, rows):
        check(self.pending is None and len(self.attempts)<2 and len(rows)==12,"proposal stage mismatch")
        old, _ = self.routed("prospective",[r[0] for r in rows])
        residual = np.asarray([r[1] for r in rows])-np.asarray(old)
        qualifying = np.flatnonzero(np.max(np.abs(residual),axis=1)>=.30)
        selected = []
        for i in qualifying:
            cluster = [int(j) for j in qualifying if abs(rows[i][0][-1]-rows[j][0][-1])<=RADIUS]
            if len(cluster)>len(selected):
                selected = cluster
        candidate = None
        record = {"id":len(self.attempts)+1,"fit_rows_sha256":digest(rows),"selected":selected,
                  "candidate":None,"baseline_promotions":{}}
        if len(selected)>=4:
            basis_rows = [rows[j] for j in selected]
            residual_slice = residual[selected]
            c = {"center":float(np.mean([r[0][-1] for r in basis_rows])),
                 "weights":self.fit(basis_rows),"version":f"candidate-{record['id']}",
                 "fit_sha256":digest(basis_rows)}
            candidate = c.copy()
            record.update(candidate=c,selected_rows_digest=digest(basis_rows),
                          mean_abs=float(np.mean(np.abs(residual_slice))),
                          max_abs_mean_signed=float(np.max(np.abs(residual_slice.mean(axis=0)))))
            if record["mean_abs"]>=.30:
                record["baseline_promotions"]["immediate"]=self.promote("immediate",c)
            if record["max_abs_mean_signed"]>=.30:
                record["baseline_promotions"]["signed"]=self.promote("signed",c)
        self.rows.extend(rows)
        self.pending=record
        return {"candidate":candidate,"id":record["id"],"selected":selected}

    def preview(self, obs):
        check(self.pending and "preview_sha" not in self.pending and len(obs)==32,"one prospective look only")
        base,_ = self.routed("prospective",obs)
        cand,route = self.routed("prospective",obs,override=True)
        forecast={"baseline":base,"candidate":cand,"route":route,"input_sha256":digest(obs)}
        self.pending["preview_sha"]=digest(forecast)
        return forecast

    def decide(self, obs, forecast, ys):
        check(self.pending and len(obs)==len(ys)==32,"validation count mismatch")
        check(digest(obs)==forecast["input_sha256"] and self.pending["preview_sha"]==digest(forecast),
              "unsealed validation forecast")
        a = np.asarray(forecast["baseline"])
        b = np.asarray(forecast["candidate"])
        y = np.asarray(ys)
        i = np.arange(len(ys))
        a_choices,b_choices = a.argmax(axis=1),b.argmax(axis=1)
        chosen = a_choices!=b_choices
        rewards = y[i,b_choices]-y[i,a_choices]
        informative = int(chosen.sum())
        wins = int((rewards>0).sum())
        p_value = sum(comb(informative,j) for j in range(wins,informative+1))/2**informative
        loss_gain = float(np.mean((y-a)**2)-np.mean((y-b)**2))
        candidate = self.pending["candidate"]
        benefit = float(np.mean(rewards))
        approved = bool(candidate and informative>=6 and p_value<=.025 and benefit>=.15 and loss_gain>=.015)
        r = {"informative":informative,"wins":wins,"p_value":p_value,"benefit":benefit,
             "loss_gain":loss_gain,"approved":approved,"validation_sha256":digest(list(map(list,zip(obs,ys))))}
        if approved:
            r["replaced"] = self.promote("prospective",candidate)
        self.pending.update(r)
        self.attempts.append(self.pending)
        self.pending=None
        # All models will see the same rows. Approved prototype weights remain frozen.
        self.rows.extend([[x,y] for x,y in zip(obs,ys,strict=True)])
        return r

    def predict(self, obs):
        output = {arm:self.routed(arm,obs)[0] for arm in ARMS}
        bank = [v for v in self.bank["prospective"] if v["active"]]
        phi = self.features(obs)
        output["route_block"] = np.mean([phi@v["weights"] for v in bank],axis=0).tolist()
        output["frozen"] = (phi@self.anchor["weights"]).tolist()
        output["rff_replay"] = (self.features(obs,True)@self.fit(self.rows,True)).tolist()
        output["limited_replay"] = (phi@self.fit(self.rows[-28:])).tolist()
        output["passive_only"] = self.routed("prospective",obs,passive=True)[0]
        return {"values":output,"routes":self.routed("prospective",obs)[1]}

    def state(self):
        return {"seed":self.seed,"bank":self.bank,"anchor":self.anchor,"attempts":self.attempts,
                "rows":self.rows,"pending":self.pending,"revision":len(self.rows),
                "replay_model_weights":self.fit(self.rows,True),"rng_policy":"deterministic_features_by_seed"}

    @classmethod
    def restore(cls, state):
        m=cls(state["seed"])
        for k in ("bank","anchor","attempts","rows","pending"):
            setattr(m,k,state[k])
        check(m.state()==state,"restore weight or lineage mismatch")
        return m
