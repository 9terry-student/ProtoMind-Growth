"""Evaluator-only dual-control dynamics with a withheld terminal objective."""
from dataclasses import dataclass
from math import tanh, exp
import numpy as np

ROOTS=[1000503897023+317*i for i in range(32)]
FAMILIES=("latch","irregular","null")
ROUTES=4
PHYSICAL_STEPS=5


@dataclass(frozen=True)
class Spec:
    root: int
    family: str
    physical: str
    channel: list
    signs: list


def design(root,i):
    rng=np.random.default_rng(root)
    f=FAMILIES[0 if i<12 else 1 if i<24 else 2]
    return Spec(root,f,f if i<24 else FAMILIES[i%2],rng.permutation(4).tolist(),rng.choice((-1,1),4).tolist())


class Episode:
    def __init__(self,spec,stream,i):
        self.spec=spec
        r=np.random.default_rng([spec.root,stream,i])
        self.u,self.v=r.normal(0,.89,2)
        self.n=r.normal(0,1,(4,2))
        self.d=r.normal(0,.26,4)
        self.gaps=(r.integers(1,5,3) if spec.physical=="irregular" else np.ones(3,dtype=int)).tolist()
        self.innovation=int(r.choice((-1,1)))
        self.clock=0
        self.trace=[]
        self.done=False

    def trace_for(self,route):
        assert self.clock==0 and 0<=route<4
        a,b=(2*(route//2)-1,2*(route%2)-1)
        u,v=self.u,self.v
        # Interventions alter different latent coordinates. An intermediate token is emitted after the first control.
        if self.spec.physical=="latch":
            first=.59*u+.57*a*v+self.d[0]
            second=tanh(.96*v+.67*b*first)+self.d[1]
            last=.71*first+.32*b*second+self.d[2]
        else:
            decay=exp(-.17*self.gaps[0])
            first=tanh(decay*u+.64*a*v)+self.d[0]
            second=tanh(exp(-.19*self.gaps[1])*v+.94*b*first)+self.d[1]
            last=tanh(exp(-.12*self.gaps[2])*first+.58*b*second)+self.d[2]
        channel=self.spec.channel[route]
        s=self.spec.signs[route]
        current=int(last>=0)*2-1
        aux1=.74*u+.57*second+.20*a*v
        aux2=.48*v+.71*b*first
        future=int(.78*aux1-.67*aux2+.18*first*second+self.d[3]>=0)*2-1
        if self.spec.family=="null":
            future=self.innovation
        signals=[(s*u,0.),(0.,s*first),(s*second,0.),(0.,s*last)]
        # Transfer observability is complementary across the available controls.
        ex=(.96,.54,1.15,.44)[channel]
        late=(1.04,.36,.77,.22)[channel]
        noise=(.34,.52,.46,.63)[channel]
        self.trace=[[0.,ex*signals[0][0]+noise*self.n[0,0],.55*self.n[0,1]],
                    [float(self.gaps[0]),noise*self.n[1,0],ex*signals[1][1]+noise*self.n[1,1]],
                    [float(sum(self.gaps[:2])),ex*signals[2][0]+noise*self.n[2,0],.55*self.n[2,1]],
                    [float(sum(self.gaps)),.55*self.n[3,0],late*signals[3][1]+noise*self.n[3,1]]]
        self.clock=4
        self.current=current
        self.future=future
        self.aux=[float(aux1+.07*self.n[3,0]),float(aux2+.07*self.n[3,1])]
        return self.trace

    def finish(self,guess,goal):
        assert self.clock==4 and not self.done and guess in (-1,1)
        self.clock+=1
        self.done=True
        sign=self.current if goal=="current" else self.future
        return {"win":int(sign==guess),"aux":self.aux}
