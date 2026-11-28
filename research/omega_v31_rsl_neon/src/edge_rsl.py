"""Prospective parent-state intervention beginning at the first eligible natural birth."""
import time
import torch

from core_rsl import BatchGraph, StatefulChild, duplicate, frozen, gain, opt_hash, predict, train, weights_hash
from core_sfk import scores
from world_rsl import make, seed

MODES = ("Real","Blocked","Restored","RandomState","UnrelatedState","Sham","Ancestor")
HORIZON = 8


class Edge:
    def __init__(self, root, family, bank, candidate, heldout):
        self.root, self.family = root, family
        self.birth, self.parent = candidate.birth, candidate.parent
        self.bank = dict(bank)
        self.depth = bank[self.parent].depth
        self.arms = {a:duplicate(candidate) for a in MODES if a != "Ancestor" or self.depth > 0}
        self.initial = {"weights":weights_hash(candidate.model),"adam":opt_hash(candidate.optimizer)}
        if any((weights_hash(c.model),opt_hash(c.optimizer)) !=
               (self.initial["weights"],self.initial["adam"]) for c in self.arms.values()):
            raise RuntimeError("Prospective clone mismatch")
        self.initial_checkpoint = {"model":candidate.model.state_dict(),"adam":candidate.optimizer.state_dict()}
        # The admitted trial will change in place, so serialize a copy detached from its model.
        from copy import deepcopy
        self.initial_checkpoint = deepcopy(self.initial_checkpoint)
        self.initial_checkpoint["anchor"] = candidate.anchor.state_dict()
        self.initial_checkpoint["initial_seed"] = candidate.model.initial_seed
        self.random = frozen(bank[self.parent].model.fresh())
        unrelated = self.random.fresh()
        unrelated_opt = torch.optim.Adam(unrelated.parameters(),lr=0.009)
        for b in range(self.birth-3,self.birth+1):
            sample = make(family,root,"unrelated_control",b,8)
            train(unrelated,unrelated_opt,sample,0.,None,3)
        self.unrelated = frozen(unrelated)
        self.alpha = 0
        self.streak = {key:0 for key in self.arms}
        self.first_streak = {}
        self.curve = []
        self.overlap = 0
        self.process_cpu = 0.
        self.record(heldout)

    def routes(self,item,age,identity):
        graph = BatchGraph(self.bank,item)
        real = graph.bus(self.parent)
        g = torch.Generator().manual_seed(seed("rsl-sham",self.root,self.birth,age,identity))
        sham = torch.randn(real.shape,generator=g)
        sham = sham * (real.square().mean()/sham.square().mean().clamp_min(1e-12)).sqrt()
        blocked = None
        ancestor = self.bank[self.parent].parent
        return {"Real":real,"Blocked":blocked,"Restored":real if age>=4 else blocked,
                "RandomState":self.random.execute(item)[1],"UnrelatedState":self.unrelated.execute(item)[1],
                "Sham":sham,"Ancestor":graph.bus(ancestor)}

    @torch.no_grad()
    def record(self,heldout):
        routes = self.routes(heldout,self.alpha,"heldout")
        background = predict(self.arms["Real"].anchor,heldout)
        rows = {}
        for arm,c in self.arms.items():
            native = predict(c.model,heldout,routes[arm])
            real = predict(c.model,heldout,routes["Real"])
            blocked = predict(c.model,heldout)
            rows[arm] = {"native":scores(background+native,heldout[0]),
                         "common_real":scores(background+real,heldout[0]),
                         "common_blocked":scores(background+blocked,heldout[0])}
        self.curve.append({"age":self.alpha,"arms":rows})

    def advance(self,tr,val,heldout,online_hash,current_base):
        self.alpha += 1
        start = time.process_time()
        with torch.no_grad():
            routes = self.routes(tr,self.alpha,"train")
            val_routes = self.routes(val,self.alpha,"validation")
        anchor = self.arms["Real"].anchor
        train_base,val_base = predict(anchor,tr),predict(anchor,val)
        for arm,c in self.arms.items():
            train(c.model,c.optimizer,tr,train_base,routes[arm],9)
            delta = predict(c.model,val,val_routes[arm])
            g = gain(val_base,delta,val)
            self.streak[arm] = self.streak[arm]+1 if g>=0.012 else 0
            if self.streak[arm]>=3 and gain(predict(current_base,val),delta,val)>0.:
                self.first_streak.setdefault(arm,self.alpha)
        if online_hash is not None and online_hash[0]==self.birth:
            if online_hash[1]!=weights_hash(self.arms["Real"].model):
                raise RuntimeError("Normal prospective branch diverged from primary learning path")
            self.overlap += 1
        self.record(heldout)
        self.process_cpu += time.process_time()-start

    def result(self):
        return {"birth":self.birth,"parent":self.parent,"parent_depth":self.depth,"initial":self.initial,
                "curve":self.curve,"normal_online_overlap_steps":self.overlap,
                "censored_age":min(self.alpha,HORIZON),
                "first_streak":{k:self.first_streak.get(k) for k in self.arms},
                "shadow_cpu":self.process_cpu,"unrelated_control_source_transitions":4*8*48}

    def checkpoint(self):
        return {"initial":self.initial_checkpoint,"parent":self.parent,"birth":self.birth,
                "final":{a:{"model":c.model.state_dict(),"adam":c.optimizer.state_dict()}
                         for a,c in self.arms.items()}}
