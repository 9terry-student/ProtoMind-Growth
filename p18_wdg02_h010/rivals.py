"""Replay and learned-module controls with a common numerical optimizer."""
import numpy as np
import torch
from torch import nn
from .core import arrays

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


class Neural:
    def __init__(self, seed, *, modular=False, width=32, steps=90):
        torch.manual_seed(seed)
        self.steps = steps
        self.width = width
        self.shared = nn.Sequential(nn.Linear(7,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
        self.heads = nn.ModuleDict()
        self.rows = {}
        self.modular = modular
        self.total_steps = 0

    def _x(self, x, a):
        return torch.tensor(np.column_stack([np.eye(3)[np.asarray(a,dtype=int)],x]),dtype=torch.float32)

    def _forward(self, stage, x):
        z = self.shared(x)
        if self.modular:
            old = [self.heads[k](torch.cat([z,z.new_zeros((len(z),6))],1))
                   for k in self.heads if k < stage]
            old = old[-3:]
            aux = torch.cat(old,1) if old else z.new_zeros((len(z),0))
            z = torch.cat([z,aux,z.new_zeros((len(z),6-aux.shape[1]))],1)
        return self.heads[stage](z)

    def learn(self, stage, rows):
        self.rows[stage] = rows
        if stage not in self.heads:
            self.heads[stage] = nn.Sequential(nn.Linear(self.width+6*self.modular,self.width//2),
                                             nn.Tanh(),nn.Linear(self.width//2,2))
        datasets = {}
        for key, ex in self.rows.items():
            x,a,y = arrays(ex)
            datasets[key] = (self._x(x,a),torch.tensor(y,dtype=torch.float32))
        opt = torch.optim.AdamW([*self.shared.parameters(),*self.heads.parameters()],lr=.009,weight_decay=.004)
        for _ in range(self.steps):
            opt.zero_grad()
            losses = {key: (self._forward(key,x)-y).square().mean() for key,(x,y) in datasets.items()}
            loss = losses[stage] + sum(v for k,v in losses.items() if k!=stage) * .22
            loss.backward()
            opt.step()
        self.total_steps += self.steps

    def predict(self, stage, x, a):
        with torch.no_grad():
            return self._forward(stage,self._x(x,a)).numpy().astype(float)

    def state(self):
        modules = {"shared":self.shared.state_dict(),"heads":self.heads.state_dict()}
        return {k:{n:t.tolist() for n,t in v.items()} for k,v in modules.items()}

    def param_count(self):
        return sum(p.numel() for m in (self.shared,self.heads) for p in m.parameters())
