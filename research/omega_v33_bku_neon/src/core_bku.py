"""BKU policies using the inherited LUK bank, lifecycle and optimizer."""
from dataclasses import dataclass
import time

from common_bku import SPEC
import numpy as np

from core_luk import BatchGraph, Candidate, Core, RankCore, Revision, revision_key
from cost_luk import Fate
from evidence_bku import Bet
from nn_np import Adam, BUS, Child, F32, gain, lin, predict, seed, train, weights_hash
from oracle_luk import probe_features, resid, ridge_r2
from policies_luk import ProbeChooseCore
from world_luk import READ, STEPS, byte_hash


class WindowBus(Child):
    """Window32 target learner with an equally shaped optional state across controls."""
    def __init__(self, init, params=None):
        super().__init__("window",init,params)
        if params is None:
            gen=np.random.default_rng(seed("bku-window-feature",init))
            self.p["bus.weight"]=gen.normal(0,.035,(20,BUS)).astype(F32)

    def copy(self):
        return WindowBus(self.initial_seed,self.p)

    def forward(self,item,bus=None,need_cache=False):
        _,_,c=super().forward(item,None,True)
        state=c["state"]
        if bus is None:
            bus=np.zeros((*state.shape[:-1],BUS),F32)
        c["bus"]=bus
        routed=state+bus@self.p["bus.weight"].T
        c["z"]=np.concatenate((routed,c["local"]),axis=-1)
        c["r0"]=np.tanh(lin(self.p,"read.0",c["z"]))
        pred=lin(self.p,"read.2",c["r0"])
        return (pred,routed[...,:BUS],c) if need_cache else (pred,routed[...,:BUS])

    def backward(self,c,dout):
        grad=super().backward(c,dout)
        back=(dout@self.p["read.2.weight"])*(1-c["r0"]**2)
        back=back@self.p["read.0.weight"][:,:20]
        grad["bus.weight"]=back.reshape(-1,20).T@c["bus"].reshape(-1,BUS)
        return grad


@dataclass
class Snapshot:
    model: Child
    parent: str | None
    bank: dict
    anchor: Child
    birth: int
    expiry: int

    def call(self,item,mode="Real",counts=None,costs=None):
        if mode=="Blocked":
            return None
        if mode=="Random":
            return self.model.fresh().forward(item)[1]
        bus=BatchGraph(self.bank,item,counts,costs=costs).bus(self.parent)
        return self.model.forward(item,bus)[1]

    def prediction(self,item):
        return self.model.forward(item,BatchGraph(self.bank,item).bus(self.parent))[0]


def strong(model,root):
    model.base=Child("window",seed("rsl-base",root))
    model.base_opt=Adam(model.base,.008)


class ExpiryMixin:
    expired=None
    def on_expire(self,c,i):
        super().on_expire(c,i)
        if self.expired is None:
            self.expired=Snapshot(c.model.copy(),c.parent,dict(self.bank),c.anchor,c.birth,i)


class Full(ExpiryMixin,Fate,RankCore):
    def __init__(self,root,use_window):
        RankCore.__init__(self,root,True)
        self.init_fate()
        if use_window:
            strong(self,root)


class Probe(ExpiryMixin,Fate,ProbeChooseCore):
    def __init__(self,root):
        ProbeChooseCore.__init__(self,root)
        self.init_fate()
        strong(self,root)


class Narrow(Full):
    def __init__(self,root,policy):
        super().__init__(root,True)
        self.policy=policy
        self.costs["probe"]=0.

    def proposal(self,i,tr,selection):
        if not self.bank:
            return super().proposal(i,tr,selection)
        self._trial_mark=self.resources["trial_updates"]
        anchor=self.base_anchor()
        graph=BatchGraph(self.bank,tr,self.resources,costs=self.costs)
        val=BatchGraph(self.bank,selection,self.resources,costs=self.costs)
        prior=BatchGraph(self.bank,self.previous,self.resources,costs=self.costs)
        with self.tick("trial_eval"):
            b,p,v=(predict(anchor,x) for x in (tr,self.previous,selection))
        parents=self.parents()
        gains={}
        if self.policy in ("Keep","BKU"):
            with self.tick("probe"):
                y,w=resid(tr,b)
                yt,wt=resid(selection,v)
                base=ridge_r2(probe_features(tr,None),y,w,probe_features(selection,None),yt,wt)
            for key in parents:
                first,second=graph.bus(key),val.bus(key)
                with self.tick("probe"):
                    gains[key]=ridge_r2(probe_features(tr,first),y,w,probe_features(selection,second),yt,wt)-base
            best=max(gains,key=gains.get) if gains else None
            programs=[("trace",None),("state",None)]
            if best is not None and gains[best]>0:
                programs.append(("state",best))
        elif self.policy=="Random":
            selected=seed("bku-random-parent",self.root,i)%(len(parents)+1)
            programs=[("state",([None]+parents)[selected])]
        else:
            programs=[("state",None)]
        trials,children=[],[]
        for kind,key in programs:
            child,opt=self.new_trial(kind,i)
            self.train_trial(child,opt,tr,b,graph.bus(key),4)
            self.train_trial(child,opt,self.previous,p,prior.bus(key),4)
            self.train_trial(child,opt,tr,b,graph.bus(key),4)
            g=self.eval_trial(child,selection,v,val.bus(key))
            depth=0 if key is None else self.bank[key].depth+1
            trials.append({"kind":kind,"parent":key,"gain":g,"depth":depth,"score":g-.001*depth})
            children.append(Candidate(child,opt,anchor,key,i))
        return self.admit(i,trials,children,{"probe":gains,"policy":self.policy})


class BKU(Narrow):
    """One expiring candidate, tested as a child-only parent with prequential evidence."""
    def __init__(self,root):
        super().__init__(root,"BKU")
        self.assay=None
        self.learning_receipt=None
        self.costs["learning_certification"]=0.
        self.resources["learning_updates"]=0
        self.resources["learning_observations_reused"]=0

    def on_expire(self,c,i):
        super().on_expire(c,i)
        if self.assay is not None or self.learning_receipt is not None:
            return
        learners=[Child("state",seed("bku-license",self.root,i)) for _ in range(3)]
        opts=[Adam(m,.009) for m in learners]
        if len({id(o.model) for o in opts})!=3 or any(o.model is not m for m,o in zip(learners,opts)):
            raise RuntimeError("Learning-only assay has shared optimizer parameters")
        self.assay={"at":i,"learners":learners,"opts":opts,"bets":[Bet(40),Bet(40)],"curve":[]}

    def route_keys(self):
        return [k for k,v in self.bank.items() if not v.meta.get("learning_only")][-3:]

    def choose_route(self,sb,row):
        if not self.route_keys():
            self.route=None
            return
        super().choose_route(sb,row)

    def after_step(self,i,tr):
        a=self.assay
        if a is None or i<=a["at"]:
            return
        with self.tick("learning_certification"):
            snap=self.expired
            start=time.process_time()
            real=snap.call(tr)
            random=snap.call(tr,"Random")
            self.resources["state_call_cpu"]+=time.process_time()-start
            route=(real,None,random)
            anchor=predict(snap.anchor,tr)
            mse=[]
            for child,bus in zip(a["learners"],route):
                value=anchor+predict(child,tr,bus)
                raw=np.square(value[:,READ]-tr[0][:,1:][:,READ])
                mse.append(np.minimum(raw,4).mean())
            delta=[float(mse[k]-mse[0]) for k in (1,2)]
            for b,z in zip(a["bets"],delta):
                b.update(z/4)
            a["curve"].append({"block":i,"delta":delta,"wealth":[float(b.wealth[0]) for b in a["bets"]]})
            for child,opt,bus in zip(a["learners"],a["opts"],route):
                train(child,opt,tr,anchor,bus,1)
            self.resources["learning_updates"]+=3
            self.resources["learning_observations_reused"]+=len(tr[0])*STEPS
            passed=(all(b.wealth[0]>=40 for b in a["bets"]) and
                    np.min(np.mean([z["delta"] for z in a["curve"]],axis=0))>=.010)
            if passed or i-a["at"]>=24:
                self.learning_receipt={"expiry":a["at"],"at":i,"passed":bool(passed),"curve":a["curve"]}
                self.assay=None
                if passed:
                    temp=Candidate(snap.model,Adam(snap.model,.009),snap.anchor,snap.parent,snap.birth)
                    key=revision_key(temp,len(self.bank))
                    depth=0 if snap.parent is None else self.bank[snap.parent].depth+1
                    effect=snap.prediction(tr)
                    parent_bus=BatchGraph(snap.bank,tr).bus(snap.parent)
                    witness_hash=byte_hash([effect,parent_bus] if parent_bus is not None else [effect])
                    self.bank[key]=Revision(key,snap.parent,depth,snap.birth,i,snap.model,snap.anchor,tr,witness_hash,
                                           {"learning_only":True})
                    self.events.append({"event":"learn_license","block":i,"key":key,"parent":snap.parent})


def build(root,arm):
    if arm=="GRU20Full":
        return Full(root,False)
    if arm=="Window32Full":
        return Full(root,True)
    if arm=="Window32Probe":
        return Probe(root)
    if arm=="Window32BKU":
        return BKU(root)
    if arm in ("Window32Keep","Window32None","Window32Random"):
        return Narrow(root,arm.removeprefix("Window32"))
    return Core(root,"WarmGRU" if arm=="GRU20" else "Window32")
