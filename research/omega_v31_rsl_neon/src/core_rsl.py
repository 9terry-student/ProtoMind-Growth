"""Cold-start SFK lifecycle with frozen recursive Revision state."""
from dataclasses import dataclass
from copy import deepcopy
import hashlib
import time

import torch
from torch.nn import functional as F

from world_rsl import STEPS, seed
from core_sfk import BUS, Child, Parent, sensory_loss
from run_sfk import byte_hash


def frozen(model):
    return deepcopy(model).eval().requires_grad_(False)


def weights_hash(model):
    return byte_hash(model.state_dict().values())


class StatefulChild(Child):
    """Expose the same state consumed by the unchanged SFK readout."""
    def execute(self, item, bus=None):
        obs, act, trace = item
        local = torch.cat((obs[:, :-1], act), dim=-1)
        if self.cell is not None:
            shape = (*local.shape[:-1], BUS)
            state, _ = self.cell(torch.cat((local, local.new_zeros(shape) if bus is None else bus), -1))
        elif self.kind == "trace":
            state = self.project(trace)
        else:
            history = F.pad(local, (0,0,31,0)).unfold(1,32,1).flatten(-2)
            state = self.project(history)
        return self.read(torch.cat((state,local),-1)), state[..., :BUS]

    def fresh(self):
        return StatefulChild(self.kind, self.initial_seed)

    def __init__(self, kind, init):
        super().__init__(kind, init)
        self.initial_seed = init


class WideTrace(Parent):
    def __init__(self, root):
        super().__init__("wide_trace", root)
        # Unused horizon heads are excluded from the one-step comparator budget.
        del self.read[1:]

    def execute(self, item, bus=None):
        obs, act, trace = item
        hidden = self.state(obs,act,trace)
        return self.forecast(hidden,act), hidden


@dataclass(frozen=True)
class Revision:
    key: str
    parent: str | None
    depth: int
    birth: int
    certified: int
    model: StatefulChild
    anchor: StatefulChild
    witness: tuple
    witness_hash: str

    def receipt(self):
        return {"key":self.key, "parent":self.parent, "depth":self.depth, "birth":self.birth,
                "certified":self.certified, "kind":self.model.kind, "initial_seed":self.model.initial_seed,
                "initial_state":"zero_at_episode_start", "weights_sha256":weights_hash(self.model),
                "anchor_sha256":weights_hash(self.anchor), "witness_sha256":self.witness_hash,
                "state":self.model.state_dict(),"anchor":self.anchor.state_dict(),"witness":self.witness}


@dataclass
class Candidate:
    model: StatefulChild
    optimizer: torch.optim.Optimizer
    anchor: StatefulChild
    parent: str | None
    birth: int
    streak: int = 0


def duplicate(candidate):
    new = candidate.model.fresh()
    new.load_state_dict(candidate.model.state_dict())
    optimizer = torch.optim.Adam(new.parameters(), lr=0.009)
    optimizer.load_state_dict(deepcopy(candidate.optimizer.state_dict()))
    return Candidate(new, optimizer, candidate.anchor, candidate.parent, candidate.birth, candidate.streak)


def opt_hash(optimizer):
    return byte_hash(t for state in optimizer.state.values() for t in state.values() if torch.is_tensor(t))


class BatchGraph:
    """One causal execution per frozen revision and sensory batch."""
    def __init__(self, bank, item, counts=None, blocked_edge=None):
        self.bank = bank
        self.item = item
        self.cache = {}
        self.active = set()
        self.counts = counts
        self.blocked_edge = blocked_edge

    @torch.no_grad()
    def run(self, key):
        if key in self.active:
            raise ValueError("Cycle in revision execution")
        if key not in self.cache:
            revision = self.bank[key]
            self.active.add(key)
            parent = revision.parent
            blocked = self.blocked_edge == (key,parent)
            if parent is not None and self.bank[parent].certified >= revision.birth:
                raise ValueError("Parent revision must predate child birth")
            bus = self.bus(None if blocked else parent)
            start = time.process_time()
            self.cache[key] = revision.model.execute(self.item,bus)
            if self.counts is not None:
                self.counts["state_call_cpu"] += time.process_time()-start
                self.counts["revision_calls"] += 1
                self.counts["revision_steps"] += self.item[1].shape[0]*STEPS
                self.counts["peak_cache_bytes"] = max(self.counts["peak_cache_bytes"],
                    sum(t.numel()*t.element_size() for pair in self.cache.values() for t in pair))
            self.active.remove(key)
        return self.cache[key]

    def bus(self,key):
        return None if key is None else self.run(key)[1]


def train(model, optimizer, item, background, bus, updates):
    for _ in range(updates):
        optimizer.zero_grad()
        pred = model.execute(item,bus)[0]
        sensory_loss(background+pred,item[0][:,1:],item[1]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        optimizer.step()


@torch.no_grad()
def predict(model,item,bus=None):
    return model.execute(item,bus)[0]


def loss(pred,item):
    return float(sensory_loss(pred,item[0][:,1:],item[1]))


def gain(bg,addition,item):
    return loss(bg,item)-loss(bg+addition,item)


def revision_key(candidate, slot):
    stamp = (candidate.parent, candidate.model.kind, candidate.birth, slot, weights_hash(candidate.model),
             weights_hash(candidate.anchor))
    return hashlib.sha256(repr(stamp).encode()).hexdigest()


class Core:
    def __init__(self, root, arm):
        self.root, self.arm = root, arm
        kind = {"Window32":"window","MonoReplay":"wide"}.get(arm,"state")
        init = seed("rsl-base",root)
        self.base = WideTrace(init) if arm == "WideTrace" else StatefulChild(kind,init)
        self.base_opt = torch.optim.Adam(self.base.parameters(),lr=0.008)
        self.bank = {}
        self.live = None
        self.route = None
        self.clock = 0
        self.replay = []
        self.events = []
        self.resources = dict(cpu=0.,state_call_cpu=0.,revision_calls=0,revision_steps=0,
                              peak_cache_bytes=0,backbone_updates=0,candidate_updates=0,
                              replay_updates=0,trial_updates=0,selection_transitions=0,
                              validation_transitions=0,train_transitions=0)

    def predict(self,item,*,account=False):
        base = predict(self.base,item)
        if self.route is None:
            return base
        graph = BatchGraph(self.bank,item,self.resources if account else None)
        return base+graph.run(self.route)[0]

    def proposal(self,i,tr,selection):
        train_graph = BatchGraph(self.bank,tr,self.resources)
        select_graph = BatchGraph(self.bank,selection,self.resources)
        anchor = frozen(self.base)
        tr_base,sel_base = predict(anchor,tr),predict(anchor,selection)
        parents = list(self.bank)[-3:] if self.arm == "RSL" else []
        programs = [("state",None),("trace",None)] + [("state",p) for p in reversed(parents)]
        trials, candidates = [], []
        for kind,parent in programs:
            model = StatefulChild(kind,seed("rsl-candidate",self.root,i))
            opt = torch.optim.Adam(model.parameters(),lr=0.009)
            train(model,opt,tr,tr_base,train_graph.bus(parent),4)
            self.resources["trial_updates"] += 4
            val_bus = select_graph.bus(parent)
            g = gain(sel_base,predict(model,selection,val_bus),selection)
            depth = 0 if parent is None else self.bank[parent].depth+1
            trials.append({"kind":kind,"parent":parent,"depth":depth,"gain":g,
                           "score":g-0.001*depth})
            candidates.append(Candidate(model,opt,anchor,parent,i))
        selected = max(range(len(trials)),key=lambda k:trials[k]["score"])
        accepted = trials[selected]["gain"] >= 0.004
        candidate = candidates[selected]
        event = {"event":"proposal","block":i,"trials":trials,"winner":selected,"accepted":accepted}
        if accepted:
            event.update({"birth_weights":weights_hash(candidate.model),"birth_adam":opt_hash(candidate.optimizer)})
        self.events.append(event)
        return candidate if accepted else None

    def step(self,tr,selection_batch,validation_batch):
        i = self.clock
        self.clock += 1
        start = time.process_time()
        self.resources["train_transitions"] += tr[1].shape[0]*STEPS
        row = {"block":i,"online_prequential":loss(self.predict(tr,account=True),tr)}
        train(self.base,self.base_opt,tr,0.,None,3)
        self.resources["backbone_updates"] += 3
        if self.arm == "MonoReplay":
            if self.replay:
                sample = self.replay[seed("rsl-replay",self.root,i)%len(self.replay)]
                train(self.base,self.base_opt,sample,0.,None,3)
                self.resources["replay_updates"] += 3
            self.replay = (self.replay+[tr])[-12:]

        born,learning_hash,selected_batch = None,None,None
        if self.arm in ("RSL","NoComposition"):
            need_trial = self.live is None and i >= 3 and i % 3 == 0 and row["online_prequential"] > 0.045
            if need_trial or self.bank:
                selected_batch = selection_batch()
                self.resources["selection_transitions"] += selected_batch[1].shape[0]*STEPS
            if self.live is not None:
                c = self.live
                tr_bus = BatchGraph(self.bank,tr,self.resources).bus(c.parent)
                train(c.model,c.optimizer,tr,predict(c.anchor,tr),tr_bus,9)
                self.resources["candidate_updates"] += 9
                learning_hash = (c.birth,weights_hash(c.model))
                val = validation_batch()
                self.resources["validation_transitions"] += val[1].shape[0]*STEPS
                val_bus = BatchGraph(self.bank,val,self.resources).bus(c.parent)
                effect = predict(c.model,val,val_bus)
                anchor_gain = gain(predict(c.anchor,val),effect,val)
                current_gain = gain(predict(self.base,val),effect,val)
                c.streak = c.streak+1 if anchor_gain >= 0.012 else 0
                age = i-c.birth
                row["validation"] = {"birth":c.birth,"age":age,"gain_anchor":anchor_gain,
                                     "gain_current":current_gain,"streak":c.streak}
                if c.streak >= 3 and current_gain > 0.:
                    slot = len(self.bank)
                    key = revision_key(c,slot)
                    depth = 0 if c.parent is None else self.bank[c.parent].depth+1
                    fingerprint = byte_hash([effect,val_bus] if val_bus is not None else [effect])
                    rev = Revision(key,c.parent,depth,c.birth,i,frozen(c.model),c.anchor,val,fingerprint)
                    self.bank[key] = rev
                    self.events.append({"event":"certify","block":i,"birth":c.birth,"depth":depth,"key":key,
                                        "kind":c.model.kind,"parent":c.parent,"witness_sha256":fingerprint})
                    self.live = None
                elif age >= 12:
                    self.events.append({"event":"expire","block":i,"birth":c.birth,"parent":c.parent})
                    self.live = None
            elif need_trial:
                self.live = self.proposal(i,tr,selected_batch)
                born = self.live
            if self.bank and selected_batch is not None:
                background = predict(self.base,selected_batch)
                graph = BatchGraph(self.bank,selected_batch,self.resources)
                route_scores = {k:gain(background,graph.run(k)[0],selected_batch)
                                for k in list(self.bank)[-3:]}
                best = max(route_scores,key=route_scores.get)
                self.route = best if route_scores[best] > 0. else None
                row["scope_route"] = self.route
                row["scope_scores"] = route_scores

        self.resources["cpu"] += time.process_time()-start
        row["resources"] = dict(self.resources)
        return row,born,learning_hash

    def checkpoint(self):
        return {"backbone":self.base.state_dict(),"backbone_adam":self.base_opt.state_dict(),
                "archive":[r.receipt() for r in self.bank.values()], "route":self.route,"clock":self.clock,
                "replay":self.replay, "zero_state_each_episode":True,
                "live":None if self.live is None else {"birth":self.live.birth,"model":self.live.model.state_dict(),
                   "anchor":self.live.anchor.state_dict(),"parent":self.live.parent,"streak":self.live.streak,
                   "adam":self.live.optimizer.state_dict()}}
