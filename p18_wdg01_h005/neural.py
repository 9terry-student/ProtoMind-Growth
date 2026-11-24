"""General action-conditional neural comparison, with externally tuned cold-start recipe."""
import numpy as np
import torch
from torch import nn


class Neural:
    def __init__(self, seed, identity, recipe):
        torch.manual_seed(seed)
        width, rate = recipe
        self.model = nn.Sequential(nn.Linear(6,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,2))
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=rate)
        self.rows={"C":[]}
        self.identity,self.token=identity,id(self)
        self.events=[]
        self.models={}
        self.mapper=None
        self.updates=0
        self.training_terms=0
        self.eval_context_actions=0
        self.forward_terms=6*width+width*width+2*width

    def alternatives(self,x):
        xs=np.repeat(np.asarray(x),3,axis=0)
        xa=np.column_stack((xs,np.tile(np.eye(3),(len(x),1))))
        with torch.no_grad():
            p=self.model(torch.tensor(xa,dtype=torch.float32)).numpy().reshape(-1,3,2)
        self.eval_context_actions+=3*len(x)
        return p,np.zeros_like(p),np.zeros_like(p)

    def predict(self,x,blocked=()):
        return self.alternatives(x)[0]

    def question(self,x,rng,guided):
        p,s,v=self.alternatives(x)
        return [int(rng.integers(len(x))),int(rng.integers(3))],p,s,v,np.zeros(p.shape[:2])

    def learn_target(self,row,committed_source):
        self.rows["C"].append(row)
        x=np.asarray([r[0] for r in self.rows["C"]])
        a=np.asarray([r[1] for r in self.rows["C"]])
        y=torch.tensor([r[2] for r in self.rows["C"]],dtype=torch.float32)
        inp=torch.tensor(np.column_stack((x,np.eye(3)[a])),dtype=torch.float32)
        for _ in range(10):
            self.optimizer.zero_grad(set_to_none=True)
            (self.model(inp)-y).square().mean().backward()
            self.optimizer.step()
            self.updates+=1
            self.training_terms+=len(x)*self.forward_terms

    def export(self):
        return {"id":self.identity,"runtime_token":self.token,
                "model":{k:v.tolist() for k,v in self.model.state_dict().items()},
                "optimizer":{str(i):{k:v.tolist() for k,v in state.items()} for i,state in self.optimizer.state_dict()["state"].items()},
                "updates":self.updates,"training_terms":self.training_terms}
