"""Learner consumes only numeric histories, anonymous actions and observations.

Frozen inherited cells route residual experts. Candidate pair additions are gated
on episode-disjoint observations. No task/regime identifier or oracle is accepted.
"""
from copy import deepcopy
import hashlib
from time import perf_counter
import numpy as np
import torch
from torch import nn
from track_b_v05.core import features
from track_b_v05.planning import Prediction

CONDITIONS=('fixed','neural','neural_small','static','growth','all_pairs','no_replay','no_gate','no_relations','no_plan_use')

class Dense(nn.Module):
    # 33*85+85+85*6+6+20 = 3426 trainable coefficients.
    def __init__(self,parameters=3426):
        super().__init__();width=(parameters-6)//40;extra=parameters-(40*width+6)
        self.scale=nn.Parameter(torch.ones(min(extra,33)));self.output_scale=nn.Parameter(torch.ones(max(0,extra-33)))
        self.net=nn.Sequential(nn.Linear(33,width),nn.SiLU(),nn.Linear(width,6))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,a):
        z=torch.cat((x,nn.functional.one_hot(a,5).float()),-1)
        n=len(self.scale);m=len(self.output_scale)
        result=self.net(torch.cat((z[:,:n]*self.scale,z[:,n:]),-1))
        return torch.cat((result[:,:m]*self.output_scale,result[:,m:]),-1)

class Sparse(nn.Module):
    def __init__(self,slots):
        super().__init__();self.blocks=nn.ParameterDict({str(s):nn.Parameter(torch.zeros(19,6)) for s in sorted(slots)})
        self.bias=nn.Parameter(torch.zeros(6))
    def add(self,s):self.blocks[str(s)]=nn.Parameter(torch.zeros(19,6))
    def forward(self,f,route):
        # All conditions evaluate 30 slots: same padded contraction work, real active allocation differs.
        zero=torch.zeros(19,6)
        weights=torch.stack([self.blocks[str(s)] if str(s) in self.blocks else zero for s in range(30)])
        all_effects=torch.einsum('nf,sfo->nso',f,weights)
        return (all_effects*route[:,:,None]).sum(1)+self.bias

class Learner:
    def __init__(self,condition,model,cells,edges,seed):
        if condition not in CONDITIONS:raise ValueError(condition)
        self.condition=condition;self.base=Prediction(model,cells,edges)
        self.cells=tuple(cells);self.map={c.identity:c.action for c in cells}
        self.initial_slots=set(range(5))|{5+self.map[e.source[0]]*5+self.map[e.target[0]] for e in edges}
        if condition=='no_relations':self.initial_slots=set(range(5))
        slots=set(range(30)) if condition=='all_pairs' else self.initial_slots
        torch.manual_seed(seed);self.rng=np.random.default_rng(seed)
        self.neural=condition in ('neural','neural_small')
        self.net=Dense(6+114*len(slots) if condition=='neural_small' else 3426) if self.neural else Sparse(slots)
        self.initial_parameters=sum(p.numel() for p in self.net.parameters())
        self.optimizer=torch.optim.Adam(self.net.parameters(),lr=.006)
        self.fit=[];self.hold=[];self.events=[];self.curves=[];self.updates=0;self.train_rows=0
        self.predict_rows=0;self.train_seconds=0.;self.gate_rows=0
        self.knowledge=[]
    def prepare(self,x,a,source):
        base,target,_=self.base.predict(x,a,source)
        target_action=np.asarray([self.map.get(int(t),int(v)) for t,v in zip(target,a)])
        prior=np.asarray([self.map.get(int(s),-1) for s in source])
        route=np.zeros((len(a),30),np.float32);route[np.arange(len(a)),target_action]=1
        valid=prior>=0;route[np.flatnonzero(valid),5+5*prior[valid]+target_action[valid]]=1
        return base,target,route
    def correction(self,x,a,route):
        if self.neural:return self.net(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(a,dtype=torch.long))
        return self.net(torch.as_tensor(features(x),dtype=torch.float32),torch.as_tensor(route))
    def predict(self,x,a,source,planning=False):
        base,target,route=self.prepare(x,a,source);self.predict_rows+=len(a)
        if self.condition=='fixed' or (planning and self.condition=='no_plan_use'):return base,target
        with torch.no_grad():correction=self.correction(x,a,route).numpy()
        return (base+correction).astype(np.float32),target
    def observe(self,episode):
        x=episode.histories();a=episode.actions;y=episode.outcomes
        # Actual predecessor is reconstructed using the same immutable inherited router.
        _,_,target=self.base.nodes(x,a);source=np.roll(target,1);source[0]=-1
        base,_,route=self.prepare(x,a,source)
        pred,_=self.predict(x,a,source)
        err=float(np.square(pred-y).mean())
        reference=float(np.median([c['mse'] for c in self.curves[-8:]])) if self.curves else err
        self.curves.append(dict(episode=len(self.curves),mse=err,rows=len(a),novel=bool(err>max(.002,2*reference))))
        row=(x,a,y-base,route,episode.identity)
        (self.hold if len(self.curves)%4==0 else self.fit).append(row)
        if self.condition=='fixed':return
        began=perf_counter()
        if len(self.curves)%4==0 and self.condition in ('growth','no_replay','no_gate','no_plan_use'):
            self.grow()
        # Identical 8x32 sampled rows and updates for every trainable condition.
        if self.fit:
            pool=self.fit[-12:] if self.condition=='no_replay' else self.fit
            recent=self.fit[-6:]
            for _ in range(8):
                rows=[]
                for j in range(32):
                    choices=recent if j<16 else pool
                    ep=choices[int(self.rng.integers(len(choices)))];i=int(self.rng.integers(len(ep[1])))
                    rows.append((ep[0][i],ep[1][i],ep[2][i],ep[3][i]))
                bx,ba,by,br=map(np.asarray,zip(*rows))
                loss=(self.correction(bx,ba,br)-torch.as_tensor(by)).square().mean()
                self.optimizer.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(),3.);self.optimizer.step()
                self.updates+=1;self.train_rows+=32
        self.train_seconds+=perf_counter()-began
    def grow(self):
        if not self.fit or not self.hold:return
        train=self.fit[-36:];hold=self.hold[-12:]
        x,a,y,r=map(np.concatenate,zip(*(e[:4] for e in train)))
        hx,ha,hy,hr=map(np.concatenate,zip(*(e[:4] for e in hold)))
        with torch.no_grad():res=y-self.correction(x,a,r).numpy();hres=hy-self.correction(hx,ha,hr).numpy()
        f=features(x);hf=features(hx)
        for s in range(5,30):
            if str(s) in self.net.blocks:continue
            take=r[:,s]>0;check=hr[:,s]>0
            if take.sum()<12 or check.sum()<6:continue
            if sum(np.any(e[3][:,s]) for e in train)<3 or sum(np.any(e[3][:,s]) for e in hold)<3:continue
            coef=np.linalg.solve(f[take].T@f[take]+.4*np.eye(19),f[take].T@res[take])
            before=float(np.square(hres[check]).mean());after=float(np.square(hres[check]-hf[check]@coef).mean())
            self.gate_rows+=int(take.sum()+check.sum())
            approved=self.condition=='no_gate' or before-after>max(.0002,.08*before)
            event=dict(at=len(self.curves),slot=s,fit_ids=[e[4] for e in train],hold_ids=[e[4] for e in hold],
                fit_rows=int(take.sum()),hold_rows=int(check.sum()),before=before,after=after,approved=approved)
            self.events.append(event)
            if approved:
                self.net.add(s)
                # Zero initialization avoids an unmetered closed-form training advantage.
                self.optimizer.add_param_group({'params':[self.net.blocks[str(s)]]})
    def snapshot(self,step):
        weights={k:v.detach().clone() for k,v in self.net.state_dict().items()}
        metadata=dict(step=step,parameters=sum(p.numel() for p in self.net.parameters()),
            sha256=hashlib.sha256(b''.join(k.encode()+v.numpy().tobytes() for k,v in weights.items())).hexdigest(),
            blocks=[] if self.neural else [dict(slot=int(k),norm=float(v.detach().norm())) for k,v in self.net.blocks.items()])
        self.knowledge.append(dict(metadata=metadata,weights=weights))
    def budget(self):
        return dict(parameters=sum(p.numel() for p in self.net.parameters()),
            trainable_parameters=0 if self.condition=='fixed' else sum(p.numel() for p in self.net.parameters()),
            initial_parameters=self.initial_parameters,
            active_relations=0 if self.neural else sum(int(s)>=5 for s in self.net.blocks),
            updates=self.updates,train_rows=self.train_rows,predict_rows=self.predict_rows,
            train_seconds=self.train_seconds,gate_rows=self.gate_rows,
            replay_rows=sum(len(e[1]) for e in self.fit),reserved_hold_rows=sum(len(e[1]) for e in self.hold))
