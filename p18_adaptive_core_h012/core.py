"""One continuous numerical learner: concepts, routing, versions, uncertainty and policy."""
import copy
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def canonical(x):
    return json.dumps(x, sort_keys=True, allow_nan=False,separators=(",",":")).encode()


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def inputs(rows):
    x=np.asarray([r["x"] for r in rows],dtype=np.float32)
    a=np.asarray([r["a"] for r in rows],dtype=int)
    return torch.from_numpy(np.column_stack([x,np.eye(3,dtype=np.float32)[a]]))


def data(rows):
    return inputs(rows), torch.tensor([r["y"] for r in rows]),torch.tensor([r["x_next"] for r in rows])


class Net(nn.Module):
    def __init__(self, mode, width=13, slots=3, z=4, share="all"):
        super().__init__()
        self.dense=mode=="dense"
        self.slots=slots
        self.z=z
        self.share=share
        if self.dense:
            self.encoder=nn.Sequential(nn.Linear(7,width),nn.Tanh(),nn.Linear(width,slots*z),nn.Tanh())
        else:
            self.w1=nn.Parameter(torch.randn(slots,width,7)*.30)
            self.b1=nn.Parameter(torch.zeros(slots,width))
            self.w2=nn.Parameter(torch.randn(slots,z,width)*.23)
            self.b2=nn.Parameter(torch.zeros(slots,z))
        self.gates=nn.Parameter(torch.zeros(2,slots))
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(slots*z+7,18),nn.Tanh(),nn.Linear(18,1)) for _ in range(2)])
        self.transition=nn.Sequential(nn.Linear(slots*z+7,18),nn.Tanh(),nn.Linear(18,4))
        self.trans_gate=nn.Parameter(torch.zeros(slots))
        self.independent=nn.Sequential(nn.Linear(7,20),nn.Tanh(),nn.Linear(20,4))

    def latents(self,x,active,block=None,override=None,flat=False):
        if self.dense:
            z=self.encoder(x).reshape(-1,self.slots,self.z)
        else:
            w1,b1,w2,b2=self.w1,self.b1,self.w2,self.b2
            if override is not None:
                k,parts=override
                def replaced(param,value):
                    return torch.cat([param[:k],value.unsqueeze(0),param[k+1:]],0)
                w1,b1,w2,b2=(replaced(p,v) for p,v in zip((w1,b1,w2,b2),parts))
            if flat:
                a=torch.tanh(F.linear(x,w1.flatten(0,1),b1.flatten()))
                z=torch.tanh(F.linear(a,torch.block_diag(*w2.unbind()),b2.flatten())).reshape(-1,self.slots,self.z)
            else:
                h=torch.tanh(torch.einsum("bi,shi->bsh",x,w1)+b1)
                z=torch.tanh(torch.einsum("bsh,szh->bsz",h,w2)+b2)
        mask=torch.arange(self.slots)<active
        if block is not None:
            mask[block]=False
        return z*mask[None,:,None]

    def output(self,x,z,ch,head=None):
        zz=(z*torch.sigmoid(self.gates[ch])[None,:,None]).flatten(1)
        return (self.heads[ch] if head is None else head)(torch.cat([x,zz],1))

    def forward(self,x,active,block=None,flat=False):
        z=self.latents(x,active,block,flat=flat)
        y=torch.cat([self.output(x,z,i) for i in range(2)],1)
        if self.share=="independent":
            nxt=self.independent(x)
        else:
            g=torch.sigmoid(self.trans_gate) if self.share=="selected" else torch.ones(self.slots)
            nxt=self.transition(torch.cat([x,(z*g[None,:,None]).flatten(1)],1))
        return y,nxt


class Core:
    def __init__(self,seed,mode="modules",width=13,active=3,share="all"):
        torch.manual_seed(seed)
        self.net=Net(mode,width,share=share)
        self.seed=seed
        self.active=active
        self.rows=[]
        self.stream=[]
        self.history=[]
        self.routes={}
        self.archives=[]
        self.dense_archives=[]
        self.optimizer_steps=0
        self.repeats=[]
        self.ref=np.array([.08,.08])
        self.block=None
        self.flat=False
        self.random=np.random.default_rng(seed)
        self.fit_members=[]
        self.archive_return_uses=0

    def fork(self):
        return copy.deepcopy(self)

    def train(self,rows,steps,joint=True,replay=True,robust=True,grow=None):
        self.rows.extend(rows)
        rows=self.rows if replay else rows
        x,y,nxt=data(rows)
        previous_active=self.active
        if grow and self.active<self.net.slots:
            with torch.no_grad():
                initial=float((self.net(x[-min(len(x),14):],self.active)[0]-y[-min(len(x),14):]).square().mean())
            if grow=="random" and self.random.random()<.60 or grow=="residual" and initial>.13:
                self.active+=1
                self.history.append({"event":"activate","slot":self.active-1,"trigger":initial,"rule":grow})
        lock=previous_active
        protected = ([p[:lock].detach().clone() for p in (self.net.w1,self.net.b1,self.net.w2,self.net.b2)]
                     if not joint and not self.net.dense and self.optimizer_steps else [])
        opt=torch.optim.AdamW(self.net.parameters(),lr=.013,weight_decay=.003)
        for _ in range(steps):
            opt.zero_grad()
            yp,tp=self.net(x,self.active,self.block,flat=self.flat)
            loss=(F.smooth_l1_loss(yp,y,beta=.32) if robust else (yp-y).square().mean())+.4*(tp-nxt).square().mean()
            loss.backward()
            opt.step()
            if protected:
                with torch.no_grad():
                    for p,v in zip((self.net.w1,self.net.b1,self.net.w2,self.net.b2),protected):
                        p[:lock].copy_(v)
        self.optimizer_steps+=steps
        self.history.append({"event":"training","rows":len(rows),"new_steps":steps,"active":self.active})

    def raw(self,x,routes=None,block=None):
        block=self.block if block is None else block
        y,nxt=self.net(x,self.active,block,flat=self.flat)
        routes=self.routes if routes is None else routes
        if routes:
            y=y.clone()
            for ch,(k,parts,head) in routes.items():
                z=self.net.latents(x,self.active,block,None if k is None else (k,parts))
                y[:,ch]=self.net.output(x,z,ch,head)[:,0]
        return y,nxt

    def predict(self,rows):
        with torch.no_grad():
            y,z=self.raw(inputs(rows))
        return y.numpy(),z.numpy()

    def calibrate(self,rows):
        self.ref=np.maximum(.015,np.median((self.predict(rows)[0]-np.asarray([r["y"] for r in rows]))**2,axis=0))
        self.repeats=list(rows)

    def dependencies(self,rows):
        x=inputs(rows)
        with torch.no_grad():
            ref=self.raw(x)[0]
            return np.asarray([((self.raw(x,block=s)[0]-ref)**2).mean(0).numpy() for s in range(self.active)])

    def snapshot(self):
        serialize=lambda m:{k:v.detach().tolist() for k,v in m.state_dict().items()}
        route=lambda d:{str(j):{"slot":k,"patch":[p.detach().tolist() for p in parts],"head":serialize(h)} for j,(k,parts,h) in d.items()}
        state={"model":serialize(self.net),"routes":route(self.routes),"archives":[route(r) for r in self.archives],
                "active":self.active,"rows":self.rows,"stream":self.stream,"repeat_calibration":self.repeats,
                "history":self.history,"rng":self.random.bit_generator.state,"optimizer_steps":self.optimizer_steps,
                "reference":self.ref.tolist(),"blocked":self.block,"flat":self.flat,
                "members":[serialize(v) for v in self.fit_members],
                "dense_archives":[serialize(v) for v in self.dense_archives]}
        return {"state":state,"sha256":digest(state)}

    def revise(self,rows,policy,steps=45,oracle=None,memory=True):
        x,y,nxt=data(rows)
        p,_=self.predict(rows)
        err=np.median((p-y.numpy())**2,axis=0)
        changed=[i for i in range(2) if err[i]>max(.045,2.7*self.ref[i])]
        if oracle is not None:
            changed=list(oracle)
        self.stream.extend(rows)
        if memory and self.archives:
            candidates=[]
            with torch.no_grad():
                for archived in self.archives:
                    e=float(torch.median(torch.abs(self.raw(x,routes=archived)[0]-y)))
                    candidates.append((e,archived))
            e,old=min(candidates,key=lambda p:p[0])
            if e < .70*float(np.median(abs(p-y.numpy()))) and changed:
                self.routes=copy.deepcopy(old)
                self.archive_return_uses+=1
                result={"event":"return","changed":changed,"slots":[]}
                self.history.append(result)
                return result
        if policy=="versioned_dense" and changed and memory and self.dense_archives:
            with torch.no_grad():
                old=min(self.dense_archives,key=lambda m:float((m(x,self.active)[0]-y).abs().median()))
                if float((old(x,self.active)[0]-y).abs().median())<.70*float(np.median(abs(p-y.numpy()))):
                    self.net=copy.deepcopy(old)
                    self.archive_return_uses+=1
                    return {"event":"return","changed":changed,"slots":[]}
        if policy in ("full_mse","full_robust","detect_full","versioned_dense"):
            allow=policy in ("full_mse","full_robust") or changed
            if allow:
                if policy=="versioned_dense" and memory:
                    self.dense_archives.append(copy.deepcopy(self.net))
                self.train(rows,steps,replay=policy=="versioned_dense",robust=policy!="full_mse")
            return {"event":"dense_update" if allow else "none","changed":changed,"slots":[]}
        if not changed or policy=="blocked":
            return {"event":"none","changed":changed,"slots":[]}
        deps=self.dependencies(rows)
        if memory:
            self.archives.append(copy.deepcopy(self.routes))
        slots=[]
        for ch in changed:
            old=self.routes.get(ch)
            head=copy.deepcopy(old[2] if old else self.net.heads[ch])
            k=None
            if policy in ("cow","random","oracle") and not self.net.dense:
                k=int(self.random.integers(self.active)) if policy=="random" else int(np.argmax(deps[:,ch]))
            if policy=="head" and old:
                k=old[0]
            modules=(self.net.w1,self.net.b1,self.net.w2,self.net.b2) if not self.net.dense else ()
            parts=[] if k is None else [nn.Parameter(p.detach().clone()) for p in
                    (old[1] if old and old[0]==k else [q[k] for q in modules])]
            opt=torch.optim.AdamW([*head.parameters(),*parts],lr=.014,weight_decay=.003)
            for _ in range(steps):
                self.net.zero_grad(set_to_none=True)
                opt.zero_grad()
                z=self.net.latents(x,self.active,self.block,None if k is None else (k,parts))
                yp=self.net.output(x,z,ch,head).squeeze(1)
                F.smooth_l1_loss(yp,y[:,ch],beta=.32).backward()
                opt.step()
            self.routes[ch]=(k,parts,head)
            if k is not None:
                slots.append([ch,k])
            self.optimizer_steps+=steps
        result={"event":"revision","changed":changed,"slots":slots,"dependency":deps.tolist(),"median_errors":err.tolist()}
        self.history.append(result)
        return result

    def uncertainty(self,rows):
        p,_=self.predict(rows)
        refs=inputs(self.repeats).numpy()
        xs=inputs(rows).numpy()
        groups={}
        for i,r in enumerate(self.repeats):
            if "condition" in r:
                groups.setdefault(r["condition"],[]).append(i)
        if groups:
            ids=list(groups.values())
            pts=refs[[i[0] for i in ids]]
            var=np.asarray([np.var([self.repeats[j]["y"] for j in i],axis=0,ddof=1) for i in ids])
            dist=((xs[:,None]-pts[None,:])**2).sum(axis=2)
            nn_ids=np.argsort(dist,axis=1)[:, :3]
            noise=np.maximum(.002,var[nn_ids].mean(axis=1))
        else:
            noise=np.tile(np.array([.01,.01]),(len(xs),1))
        # Nearby repeated variance estimates future observation noise; disagreement is an epistemic proxy.
        with torch.no_grad():
            x=inputs(rows)
            candidates=[p]+[self.raw(x,routes=r)[0].numpy() for r in self.archives[-3:]]
            candidates.extend(m(x,self.active)[0].numpy() for m in self.fit_members)
            epi=np.std(np.stack(candidates),axis=0) if len(candidates)>1 else np.tile(np.sqrt(self.ref)*.5,(len(xs),1))
        ale=np.sqrt(noise)
        return p,ale,epi

    def parameter_count(self):
        active=sum(p.numel() for n,p in self.net.named_parameters()
                   if (not n.startswith("independent.") or self.net.share=="independent")
                   and (not n.startswith("transition.") or self.net.share!="independent"))
        return active+sum(sum(p.numel() for p in parts)+sum(p.numel() for p in h.parameters()) for _,parts,h in self.routes.values())
