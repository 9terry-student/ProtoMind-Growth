
"""Same policy bank and observations; one extra learned utility correction in F4."""
from time import process_time

import numpy as np
from wdg01a.common import check,digest

OPTIONS=("reuse","repair","fresh")
MAX_VERSIONS=7


def basis(obs):
    x=np.asarray(obs)[:,:6]
    u,v,p,q,t,j=x.T
    return np.column_stack((1+0*u,x,p*q,q*q,t*j,u*v,np.sin(3*u),np.sin(3*q)))


def weighted_fit(x,y,reg,prior=None):
    mat=x.T@x+reg*np.eye(x.shape[1])
    right=x.T@y
    if prior is not None:
        right+=reg*np.asarray(prior)
    return np.linalg.solve(mat,right).tolist()


def rules_loss(p,y):
    idx=np.arange(len(p))
    policy=y[idx,p.argmax(axis=1)]
    regret=y.max(axis=1)-policy
    return regret+0.04*np.mean((p-y)**2,axis=1)


class Learner:
    def __init__(self,seed):
        self.seed=seed
        self.bank=[]
        self.history=[]
        self.meta=[]
        self.choices=[]
        self.active=None
        self.cpu={k:0. for k in ("candidates","meta","single_stage_selector","replay")}

    def replay_basis(self,obs):
        x=np.asarray(obs)
        rng=np.random.default_rng(self.seed)
        rff=np.cos(x@rng.normal(0.,1.4,(7,48))+rng.uniform(-np.pi,np.pi,48))/4.
        b=basis(obs)
        z=x[:,6,None]
        return np.column_stack((b,b*z,b*z*z,rff))

    @staticmethod
    def predict_weights(w,x):
        return (basis(x)@np.asarray(w)).tolist()

    @staticmethod
    def seal_version(w,rows,index):
        body={"index":index,"weights":w,"rows_sha":digest(rows),"cue":float(np.mean([r[0][-1] for r in rows]))}
        return {**body,"content_sha":digest(body)}

    def init(self,rows):
        check(not self.bank and len(rows)==96,"initial budget")
        x,y=zip(*rows,strict=True)
        w=weighted_fit(basis(x),np.asarray(y),.20)
        self.bank=[self.seal_version(w,rows,0)]
        self.history=list(rows)
        return self.bank[0]

    def start(self,rows):
        check(self.active is None and len(rows)==16 and len(self.bank)<MAX_VERSIONS,"stage budget")
        started=process_time()
        x,y=zip(*rows,strict=True)
        x,y=np.asarray(x),np.asarray(y)
        cue=float(x[:,6].mean())
        def risk(v):
            p=np.asarray(self.predict_weights(v["weights"],x))
            return float(np.mean(rules_loss(p,y))+.05*abs(v["cue"]-cue))
        candidate=min(self.bank,key=lambda v:(risk(v),v["index"]))
        fresh=weighted_fit(basis(x),y,.20)
        repaired=weighted_fit(basis(x),y,3.0,candidate["weights"])
        active={"weights":{"reuse":candidate["weights"],"fresh":fresh,"repair":repaired},"parent":candidate,
                "fit_sha":digest(rows),"fit_risks":{k:float(rules_loss(np.asarray(self.predict_weights(w,x)),y).mean())
                                                    for k,w in (("reuse",candidate["weights"]),("repair",repaired),("fresh",fresh))},
                "fit_rows":rows,"cue_distance":abs(cue-candidate["cue"])}
        self.history.extend(rows)
        self.active=active
        self.cpu["candidates"]+=process_time()-started
        return {"archive_version":candidate["index"],"content_sha":candidate["content_sha"],"fit_sha":active["fit_sha"]}

    def before_selection(self,obs):
        check(self.active is not None,"no stage")
        return {k:self.predict_weights(w,obs) for k,w in self.active["weights"].items()}

    def choose(self,obs,ys):
        check(len(obs)==len(ys)==8 and "choice" not in self.active,"selection budget")
        started=process_time()
        y=np.asarray(ys)
        p=self.before_selection(obs)
        stats={}
        for k,r in p.items():
            loss=rules_loss(np.asarray(r),y)
            stats[k]=[1.,float(loss.mean()),float(loss.std()),self.active["fit_risks"][k],
                      self.active["cue_distance"],float(k=="reuse"),float(k=="repair")]
        fixed=min(OPTIONS,key=lambda k:(stats[k][1],OPTIONS.index(k)))
        self.cpu["single_stage_selector"]+=process_time()-started
        t=process_time()
        if self.meta:
            x,z=zip(*self.meta,strict=True)
            correction=weighted_fit(np.asarray(x),np.asarray(z),1.4)
        else:
            correction=[0.]*7
        risk={k:max(0.,v[1]+float(np.asarray(v)@correction)) for k,v in stats.items()}
        chosen=min(OPTIONS,key=lambda k:(risk[k],OPTIONS.index(k)))
        self.cpu["meta"]+=process_time()-t
        self.active.update(choice=chosen,fixed_choice=fixed,stats=stats,estimated=risk,probe_sha=digest([obs,ys]))
        self.history.extend([[x,y] for x,y in zip(obs,ys,strict=True)])
        t=process_time()
        rx,ry=zip(*self.history,strict=True)
        self.active["replay"]=weighted_fit(self.replay_basis(rx),np.asarray(ry),.60)
        self.cpu["replay"]+=process_time()-t
        return {"adaptive":chosen,"fixed":fixed,"risk":risk,"features":stats,
                "meta_training_examples":len(self.meta),"old_version":self.active["parent"]["index"],
                "old_content_sha":self.active["parent"]["content_sha"]}

    def predict(self,obs):
        d=self.active
        p=self.before_selection(obs)
        alternate=np.asarray(obs).copy()
        alternate[:,:6]=np.roll(alternate[:,:6],2,axis=1)
        altered=self.predict_weights(d["weights"]["reuse"],alternate)
        actual=d["choice"]
        return {"reuse":p["reuse"],"repair":p["repair"],"fresh":p["fresh"],
                "adaptive":p[actual],"fixed_selector":p[d["fixed_choice"]],
                "content_ablation":altered if actual=="reuse" else p[actual],
                "reuse_blocked":p["fresh"] if actual!="fresh" else p[actual],
                "full_replay":(self.replay_basis(obs)@np.asarray(d["replay"])).tolist()}

    def feedback(self,obs,ys):
        check("choice" in self.active and len(obs)==len(ys)==12,"feedback budget")
        d=self.active
        p=self.before_selection(obs)
        y=np.asarray(ys)
        actual={k:float(rules_loss(np.asarray(p[k]),y).mean()) for k in ("reuse","fresh","repair")}
        for k,l in actual.items():
            feats=d["stats"][k]
            self.meta.append([feats,l-feats[1]])
        self.history.extend([[x,y] for x,y in zip(obs,ys,strict=True)])
        # Same frozen bank policy is available to all selector ablations.
        v=self.seal_version(d["weights"]["fresh"],d["fit_rows"],len(self.bank))
        self.bank.append(v)
        row={"choice":d["choice"],"fixed_choice":d["fixed_choice"],"old_index":d["parent"]["index"],
             "old_content_sha":d["parent"]["content_sha"],"banked":v,"feedback_sha":digest([obs,ys]),
             "validation_losses":actual,"estimated":d["estimated"]}
        self.choices.append(row)
        self.active=None
        return row

    def state(self):
        # CPU counters are telemetry, separate from scientific state.
        return {"seed":self.seed,"bank":self.bank,"history":self.history,"meta":self.meta,
                "choices":self.choices,"active":self.active,"revision":len(self.history)}

    @classmethod
    def restore(cls,data):
        obj=cls(data["seed"])
        for k in ("bank","history","meta","choices","active"):
            setattr(obj,k,data[k])
        for v in obj.bank:
            check(digest({k:x for k,x in v.items() if k!="content_sha"})==v["content_sha"],"version checksum")
        check(obj.state()==data,"state mismatch")
        return obj
