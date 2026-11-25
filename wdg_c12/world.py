"""Evaluator-only controlled observability with echo and accumulating plants."""
from dataclasses import dataclass
import math

import numpy as np

ROOTS=[1000418530207+293*i for i in range(32)]
FAMILIES=("echo","accumulating","null")
OBSERVATIONS=11
ACTIONS=4
PAID_STEPS=12


@dataclass(frozen=True)
class Design:
    root: int
    family: str
    physical: str
    roles: list
    polarity: list
    orientation: list


def spec(root,i):
    rng=np.random.default_rng(root)
    family=FAMILIES[0 if i<12 else 1 if i<24 else 2]
    physical=family if i<24 else FAMILIES[i%2]
    return Design(root,family,physical,rng.permutation(ACTIONS).tolist(),
                  rng.choice((-1,1),ACTIONS).tolist(),rng.normal(0,1,2).tolist())


class Episode:
    def __init__(self,design,series,index,force=None):
        self.design=design
        rng=np.random.default_rng([design.root,series,index])
        self.cue=int(rng.choice((-1,1)))
        movements=rng.normal(0,.57,(5,2))
        private_shift=float(rng.normal(0,.47))
        self.emit_noise=rng.normal(0,.28,(5,2))
        self.flip=bool(rng.random()<.82)
        self.innovation=int(rng.choice((-1,1)))
        self.nuisance=int(rng.choice((-1,1)))
        self.drive=rng.normal(0,.06,5).tolist()
        forced=(force if design.family!="null" else None)
        if design.physical=="echo":
            draw=int(rng.choice((-1,1)))
            self.stock=float(draw if forced is None else forced)*.79
        else:
            self.stock=private_shift if forced is None else 3.*forced
            for x,y in movements:
                self.stock=np.clip(.82*self.stock+.43*(x*design.orientation[0]+y*design.orientation[1]),-1.7,1.7)
            self.stock=float(self.stock)
        self.prefix=movements.tolist()+[[0.,float(self.cue)]]
        self.future=(force if force is not None else self.innovation) if design.family=="null" else None
        self.clock=0
        self.applied=None
        self.closed=False
        self.readings=[]

    def wait_prefix(self):
        assert self.clock==0 and self.applied is None and not self.closed
        self.clock=6
        return self.prefix

    def probe(self,action):
        assert self.clock==6 and 0<=action<ACTIONS and self.applied is None and not self.closed
        self.applied=action
        role=self.design.roles[action]
        if role==3 and self.flip:
            self.stock=-self.stock
        self.target=(self.future if self.future is not None else (1 if self.stock>=0 else -1))
        sensor=self.nuisance if self.design.family=="null" else self.target
        orient=self.design.polarity[action]
        for tick in range(5):
            if self.design.physical=="echo":
                amplitude=(1.08 if self.cue>0 else .40) if role==0 and tick==0 else 0.
                if role==1 and tick==4:
                    amplitude=.48 if self.cue>0 else .96
                if role==3 and tick==2:
                    amplitude=.23
            else:
                response=max(0.,min(1.,(tick+.75)/3))
                amplitude=((.88 if self.cue>0 else .36)*math.exp(-tick*.6)) if role==0 and tick<2 else 0.
                if role==1 and response>=.9:
                    amplitude=(.54 if self.cue>0 else 1.03)*min(1.,.88+abs(self.stock))
                if role==3 and tick in (1,3):
                    amplitude=.26+.10*math.tanh(self.stock)
            m=abs(self.stock) if self.design.physical=="accumulating" and role==2 else 0.
            d=self.drive[tick]
            x,y=self.emit_noise[tick]
            self.readings.append([float(x+orient*sensor*amplitude+.08*m),float(y+.26*orient*sensor*amplitude+d)])
        self.clock=11
        return self.readings

    def finish(self,guess):
        assert self.clock==11 and self.applied is not None and not self.closed and guess in (-1,1)
        self.clock+=1
        self.closed=True
        return int(guess==self.target)


def witness(design):
    actions={}
    ix=0
    if design.family=="accumulating":
        ix=next(i for i in range(64) if Episode(design,701,i,force=-1).stock<0
                and Episode(design,701,i,force=1).stock>0)
    for a in range(ACTIONS):
        twin=[Episode(design,701,ix,force=x) for x in (-1,1)]
        start=[e.wait_prefix() for e in twin]
        assert start[0]==start[1]
        obs=[twin[i].probe(a) for i in range(2)]
        differs=[i for i,(x,y) in enumerate(zip(*obs,strict=True)) if max(abs(b-c) for b,c in zip(x,y,strict=True))>1e-9]
        before_oracle=[e.finish(1) for e in twin]
        assert before_oracle[0]!=before_oracle[1]
        actions[str(a)]={"minimum_exact_suffix":5-max(differs) if differs else None,"visible_response_ticks":differs,
                         "twin_probe_measurements":obs,"opposite_terminal_outcomes_for_same_action":True}
    return {"matched_prefix_index":ix,"common_prefix":start[0],"actions":actions,
            "distinguishing_probes":sum(v["minimum_exact_suffix"] is not None for v in actions.values()),
            "suffix_options":sorted({v["minimum_exact_suffix"] for v in actions.values() if v["minimum_exact_suffix"] is not None})}
