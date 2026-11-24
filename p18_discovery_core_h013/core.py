"""Learned representation and executable rival revision models."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

HYPOTHESES=("retain_current","retain_archived","action_revision","local_revision","related_revision","fresh_relation")
WIDTH=16
BETA=.28


def canonical(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,separators=(",",":")).encode()


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def xrows(rows):
    return np.asarray([[*r["x"],*(np.eye(3)[r["a"]])] for r in rows])


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(5,24),nn.Tanh(),nn.Linear(24,WIDTH),nn.Tanh())
        self.y=nn.Linear(WIDTH,2)
        self.step=nn.Linear(WIDTH,2)

    def forward(self,x):
        h=self.net(x)
        return self.y(h),self.step(h),h


def new_model(seed):
    # The only torch randomness is scoped initialization; all fits use full batches.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Encoder()


def export(net):
    return {k:v.detach().tolist() for k,v in net.state_dict().items()}


def from_weights(weights):
    net=new_model(0)
    net.load_state_dict({k:tensor(v) for k,v in weights.items()})
    return net


class Warm:
    def __init__(self,seal):
        self.seal=seal
        s=seal["model"]
        assert digest(s)==seal["sha256"]
        self.net=from_weights(s["current"])
        self.archived=from_weights(s["archived"])
        self.rows=s["rows"]
        self.raw_step=np.asarray(s["raw_step"])
        self.noise_examples=np.asarray(s["noise_examples"])
        self.noise_vars=np.asarray(s["noise_vars"])
        self.seed=s["seed"]

    @classmethod
    def train(cls,seed,batches,calibration,steps):
        net=new_model(seed)
        history=[]
        rows=[]
        archived=None
        for stage,block in enumerate(batches):
            rows+=block
            _optimize(net,rows,steps,trans=True)
            current=export(net)
            if archived is None:
                archived=current
            history.append({"stage_index":stage,"weights_sha256":digest(current),"rows_sha256":digest(rows),"rows":len(rows)})
        groups=defaultdict(list)
        for r in calibration:
            groups[r["id"]].append(r)
        examples=xrows([r[0] for r in groups.values()])
        ys=np.array([np.var([o["y"] for o in rs],axis=0,ddof=1) for rs in groups.values()])
        x=xrows(rows)
        tr=np.linalg.solve(x.T@x+np.eye(x.shape[1])*.10,x.T@np.asarray([r["x_next"] for r in rows]))
        state={"seed":seed,"config":{"inputs":5,"hidden":24,"feature_width":WIDTH,"outputs":2,"transition":2,"beta":BETA},
               "current":current,"archived":archived,"lineage":history,"rows":rows,
               "raw_step":tr.tolist(),"calibration":calibration,"noise_examples":examples.tolist(),"noise_vars":ys.tolist(),
               "rng_contract":"scoped torch initialization; no global RNG is consumed during fitting; per-arm PCG64 separately sealed"}
        return cls({"model":state,"sha256":digest(state)})

    def observe(self,rows,content="normal"):
        x=xrows(rows)
        with torch.no_grad():
            y,n,h=self.net(tensor(x))
            old=self.archived(tensor(x))[0]
            if content=="swap":
                mirror=x.copy()
                mirror[:,:2]*=-1
                mirror[:,2:]=mirror[:,[4,3,2]]
                old=self.archived(tensor(mirror))[0]
        return x,y.numpy(),old.numpy(),h.numpy(),n.numpy()

    def noise(self,x):
        delta=x[:,None]-self.noise_examples[None]
        ix=np.argsort((delta**2).sum(2),axis=1)[:,:3]
        return np.maximum(.005,self.noise_vars[ix].mean(1))


def _optimize(net,rows,steps,*,trans=False,cutoff=None):
    x=tensor(xrows(rows))
    y=tensor([r["y"] for r in rows])
    nx=tensor([r["x_next"] for r in rows])
    opt=torch.optim.AdamW(net.parameters(),lr=.012 if trans else .008,weight_decay=.004)
    completed=0
    for _ in range(steps):
        if cutoff is not None and time.process_time()>=cutoff:
            break
        opt.zero_grad()
        pred,n,_=net(x)
        loss=nn.functional.smooth_l1_loss(pred,y,beta=BETA)
        if trans:
            loss+=.45*nn.functional.smooth_l1_loss(n,nx,beta=BETA)
        loss.backward()
        opt.step()
        completed+=1
    return completed


def optimize_replay(warm,obs,steps,cutoff):
    net=from_weights(warm.seal["model"]["current"])
    # The same permanently ordered replay subsample is used for every source.
    rows=warm.rows[::5]+list(obs)*4
    n=_optimize(net,rows,steps,cutoff=cutoff)
    return net,n


def optimize_patch(warm,rows,steps,cutoff,kind):
    net=from_weights(warm.seal["model"]["current"])
    h=warm.observe(warm.rows)[3]
    # Learned dependency is the effect of removing a latent block from the actual linear readout.
    weights=net.y.weight.detach().numpy()
    impacts=[float(np.mean((h[:,i*5:i*5+5]@weights[:,i*5:i*5+5].T)**2)) for i in range(3)]
    slot=None
    if kind=="COW_LEARNED":
        slot=int(np.argmax(impacts))
    elif kind=="COW_RANDOM":
        slot=int(np.random.default_rng(warm.seed).integers(3))
    layer=net.net[2]
    kept=None
    params=list(net.y.parameters())
    if slot is not None:
        kept=torch.ones(WIDTH,dtype=torch.bool)
        kept[slot*5:slot*5+5]=False
        immutable=(layer.weight.detach().clone(),layer.bias.detach().clone())
        params+=list(layer.parameters())
    opt=torch.optim.AdamW(params,lr=.008,weight_decay=.004)
    x=tensor(xrows(rows)); y=tensor([r["y"] for r in rows])
    completed=0
    for _ in range(steps):
        if time.process_time()>=cutoff:
            break
        net.zero_grad(set_to_none=True)
        pred,_,_=net(x)
        nn.functional.smooth_l1_loss(pred,y,beta=BETA).backward()
        opt.step()
        if kept is not None:
            with torch.no_grad():
                layer.weight[kept]=immutable[0][kept]
                layer.bias[kept]=immutable[1][kept]
        completed+=1
    return net,completed,slot,impacts


def design(x,y,old,h,kind):
    one=np.ones((len(x),1))
    raw=np.column_stack([one,x,x[:,:2]**2,x[:,0]*x[:,1]])
    if kind=="action_revision":
        return np.column_stack([one,x[:,2:]])
    if kind=="local_revision":
        return np.column_stack([one,h,x[:,2:],(h[:,:,None]*x[:,None,2:]).reshape(len(x),-1)])
    if kind=="related_revision":
        return np.column_stack([one,y,old-y,y[:,1]**2,y[:,1:2]*x[:,2:]])
    if kind=="fresh_relation":
        return np.column_stack([raw,h])
    if kind=="generic":
        return np.column_stack([raw,h,h[:,:5]*x[:,2:3],h[:,:5]*x[:,4:5]])
    if kind=="fixed":
        return np.column_stack([raw,np.cos(2*h),np.sin(2*h)])
    if kind.startswith("cow_"):
        slot=int(kind[-1])
        return np.column_stack([raw,h[:,slot*5:slot*5+5]])
    raise ValueError(kind)


class Ridge:
    def __init__(self,width):
        self.inv=np.eye(width)*.65
        self.weights=np.zeros((width,2))
        self.updates=0

    def prior(self,x):
        a=x@self.inv
        return x@self.weights,np.sum(a*x,axis=1)

    def observe(self,x,y):
        base=x@self.weights
        residual=y-base
        robust=min(1., BETA/max(1e-10,float(np.max(abs(residual)))))
        u=self.inv@x
        den=1/robust+x@u
        self.weights+=np.outer(u,residual)/den
        self.inv-=np.outer(u,u)/den
        self.updates+=1

    def state(self):
        return {"inv":self.inv.tolist(),"weights":self.weights.tolist(),"updates":self.updates}


class Learner:
    def __init__(self,warm,kind="core",effect="normal"):
        self.warm=warm
        self.kind=kind
        self.effect=effect
        self.rows=[]
        self.rng=np.random.default_rng(warm.seed)
        modes = HYPOTHESES if kind=="core" else ("retain_current","retain_archived","generic") if kind=="general_versioned" else (kind,)
        if effect=="formation_block":
            modes=("fresh_relation",)
        if effect=="use_block":
            modes=("retain_current","retain_archived","fresh_relation")
        if kind=="cow_learned" or kind=="cow_random":
            x,y,o,h,n=warm.observe(warm.rows)
            impact=np.asarray([np.var(h[:,i*5:(i+1)*5],axis=0).mean() for i in range(3)])
            slot=int(np.argmax(impact)) if kind=="cow_learned" else int(self.rng.integers(3))
            modes=(f"cow_{slot}",)
        self.modes=list(modes)
        self.log_support=np.zeros(len(modes))
        self.regressions={}
        start=warm.observe(warm.rows[:1])
        for mode in modes:
            if not mode.startswith("retain"):
                self.regressions[mode]=Ridge(design(*start[:4],mode).shape[1])

    def _parts(self,rows,content=None):
        x,m,old,h,n=self.warm.observe(rows,"swap" if (content or self.effect)=="swap" else "normal")
        states=[]
        features={}
        for k in self.modes:
            if k.startswith("retain"):
                seed=m if k=="retain_current" else old
                states.append((seed,np.full(len(x),.025)))
            else:
                z=design(x,m,old,h,k)
                correction,unc=self.regressions[k].prior(z)
                base=np.zeros_like(m) if k=="fresh_relation" else m
                states.append((base+correction,unc))
                features[k]=(z,base)
        return states,features,x,n

    def posterior(self):
        w=np.exp(self.log_support-self.log_support.max())
        return w/w.sum()

    def forecast(self,rows,*,exclude_archive=False,content=None):
        states,_,x,n=self._parts(rows,content)
        y=np.stack([p for p,_ in states])
        lev=np.stack([a for _,a in states])
        post=self.posterior()
        if exclude_archive and "retain_archived" in self.modes:
            post[self.modes.index("retain_archived")]=0.
            post/=post.sum()
        mean=np.einsum("m,mij->ij",post,y)
        epistemic=np.einsum("m,mij->ij",post,(y-mean)**2)+.018*np.einsum("m,mi->i",post,lev)[:,None]
        noise=self.warm.noise(x)
        return mean,n,y,post,np.sqrt(np.maximum(.001,epistemic)),np.sqrt(noise)

    def update(self,row):
        states,features,x,n=self._parts([row])
        v=np.asarray(row["y"])
        noise=np.sqrt(self.warm.noise(x)[0]+.032)
        for i,k in enumerate(self.modes):
            yhat=states[i][0][0]
            err=(v-yhat)/noise
            # Robust log score uses predictions made before fitting this observation.
            self.log_support[i]-=float(np.where(abs(err)<1.5,.5*err**2,1.5*(abs(err)-.75)).mean())*.80
            if k in self.regressions:
                z,base=features[k]
                self.regressions[k].observe(z[0],v-base[0])
        self.log_support-=self.log_support.max()
        self.rows.append(deepcopy(row))

    def seal(self):
        data={"kind":self.kind,"effect":self.effect,"warm":self.warm.seal["sha256"],"modes":self.modes,
              "log_support":self.log_support.tolist(),"rng":self.rng.bit_generator.state,
              "rows":self.rows,"models":{k:v.state() for k,v in self.regressions.items()}}
        data=json.loads(canonical(data))
        return {"model":data,"sha256":digest(data)}

    @classmethod
    def restore(cls,warm,seal):
        d=seal["model"]
        if digest(d)!=seal["sha256"] or warm.seal["sha256"]!=d["warm"]:
            raise ValueError("Invalid evidence checkpoint")
        c=cls(warm,d["kind"],d["effect"])
        c.modes=d["modes"]
        c.log_support=np.asarray(d["log_support"])
        c.rows=deepcopy(d["rows"])
        c.rng.bit_generator.state=deepcopy(d["rng"])
        c.regressions={}
        for k,v in d["models"].items():
            c.regressions[k]=Ridge(len(v["weights"]))
            c.regressions[k].inv=np.asarray(v["inv"])
            c.regressions[k].weights=np.asarray(v["weights"])
            c.regressions[k].updates=v["updates"]
        return c
