"""Evaluator-only continuous plants with delayed actuation or bounded hysteresis."""
from dataclasses import dataclass
import math

import numpy as np

HISTORY=5
ACTIONS=(-1,0,1)
KINDS=("shared","revision","independent","null")
FAMILIES=("delay","hysteresis")
ROOTS=[1000331296001+271*i for i in range(32)]


@dataclass(frozen=True)
class Design:
    root: int
    family: str
    kind: str
    matrix: list
    delay: list
    scales: list
    signs: list


def design(root,index):
    rng=np.random.default_rng(root)
    theta=rng.uniform(0,2*np.pi)
    matrix=[[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]]
    return Design(root,FAMILIES[index%2],KINDS[index//8],matrix,rng.integers(1,4,2).tolist(),
                  rng.uniform(.42,.71,2).tolist(),rng.choice([-1,1],2).tolist())


class Plant:
    def __init__(self,spec,stage,stream):
        self.spec,self.stage=spec,stage
        self.rng=np.random.default_rng([spec.root,stage,stream])
        self.history=[[0.,0.,0] for _ in range(HISTORY)]
        self.stock=[0.,0.]
        self.velocity=[0.,0.]
        self.t=0
        self.innovation=self.rng.normal(0,.57,(220,2))
        self.sensors=np.empty_like(self.innovation)
        prev=np.zeros(2)
        for i,row in enumerate(self.innovation):
            prev=np.clip(.37*prev+row,-1.5,1.5)
            self.sensors[i]=prev
        self.output_noise=self.rng.normal(0,.025,220)
        q=int(self.rng.integers(-1,2))
        mask=self.rng.integers(-1,2,220)
        self.targets=(.33*mask+.1*q).tolist()
        for _ in range(HISTORY+2):
            self.take(int(self.rng.integers(-1,2)))

    def observation(self):
        sensors=self.sensors[self.t].tolist()
        return [x for row in self.history for x in row]+sensors

    def outcomes(self,a):
        mat,d,s,sign=self.spec.matrix,self.spec.delay,self.spec.scales,self.spec.signs
        after=[]
        velocity=[]
        for k in range(2):
            x,y,old_a=self.history[-d[k]]
            sensor=mat[k][0]*x+mat[k][1]*y
            if self.spec.family=="delay":
                v=0.
                z=.41*self.stock[k]+.59*math.tanh((1.25+.27*k)*sensor+.52*sign[k]*old_a)+.07*sign[k]*a
            else:
                v=.69*self.velocity[k]+.42*sensor+.29*sign[k]*old_a
                z=max(-1.1,min(1.1,.84*self.stock[k]+.48*math.tanh(1.4*v)+.09*sign[k]*a))
            after.append(z)
            velocity.append(v)
        u,v=after[0]+s[0]*a,after[1]-s[1]*a
        style=self.spec.kind
        if self.stage==0:
            y=u
        elif self.stage==1:
            y=v
        elif style=="null":
            y=.62*self.innovation[self.t+2,0]+.47*a
        elif style=="independent":
            x0,x1=self.sensors[self.t]
            driver=math.sin(2.6*x0-1.9*x1)
            y=.63*driver + .55*a + (.22*driver*self.stock[1] if self.stage==3 else 0.)
        else:
            compound=.57*u-.47*v+.56*u*v
            y=compound if self.stage==2 else .78*compound+.36*math.tanh(1.5*v)
            if self.stage==3 and style=="revision" and self.sensors[self.t][0]>.23:
                y=.49*u+.72*v-.59*u*v
        return float(y+self.output_noise[self.t]),after,velocity

    def costs(self):
        target=self.targets[self.t]
        return [(self.outcomes(a)[0]-target)**2+.016*a*a for a in ACTIONS]

    def take(self,a):
        y,self.stock,self.velocity=self.outcomes(a)
        self.history=[*self.history[1:],self.sensors[self.t].tolist()+[a]]
        self.t+=1
        return y


def samples(spec,stage,stream,n):
    plant=Plant(spec,stage,stream)
    out=[]
    for _ in range(n):
        a=int(plant.rng.integers(-1,2))
        x=plant.observation()+[a]
        y=plant.take(a)
        out.append([x,y])
    return out
