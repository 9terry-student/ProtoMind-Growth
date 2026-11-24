
"""Evaluator-only disjoint A->B->C environments."""
import numpy as np


class World:
    def __init__(self, seed, kind, family):
        self.rng=np.random.default_rng(seed)
        self.kind,self.family=kind,family
        self.theta=self.rng.normal(0.,1.,6)
        self.betas=self.rng.choice((-1,1),3)
        self.quad=self.rng.integers(2,size=2).tolist()

    def rows(self, phase, n):
        x=self.rng.uniform(-1,1,(n,8))
        u,v,p,q,t,j,context,probe=x.T
        risk=self.theta
        if self.family=="periodic":
            d=risk[0]*np.sin(3*u)+risk[1]*v+risk[2]*np.sin(3*p)+risk[3]*q+risk[4]*t*j+risk[5]*u*v
        else:
            d=risk[0]*u+risk[1]*v+risk[2]*p*q+risk[3]*t+risk[4]*j*u+risk[5]*u*v
        d=np.tanh(.9*d)
        g=np.tanh(.2*u+.15*v+1.7*context-1.37*p)
        h=np.tanh(1.3*q-.7*t+1.9*j*p)
        c0=(context>=0)==bool(self.quad[0])
        c1=(probe>=0)==bool(self.quad[1])
        if self.kind=="overlap":
            c0=(context+self.rng.normal(0,.5,n)>=0)==bool(self.quad[0])
        if self.kind=="probe":
            # Sensor 7 is acquired through one standardized extra observation.
            c0=c1
        if self.kind=="alias":
            c0=self.rng.random(n)>.52
            c1=self.rng.random(n)>.45
        causes=np.zeros(n,dtype=int)
        if phase==1:
            causes[c0]=1
        if phase==2:
            causes[c1]=2
            if self.kind=="exceptions":
                causes[c0&~c1]=1
        if self.kind=="rare":
            causes=np.where(c0&c1,causes,0)
        if self.kind=="recurrence" and phase==2:
            causes[:]=0
        if self.kind in ("stable","sensor_only"):
            causes[:]=0
        if self.kind=="sensor_only" and phase>0:
            x[:,-2:]*=-1
        if phase>0 and self.kind in ("iid","no_common"):
            causes[:]=3
        y=np.choose(causes,[d,-d+.13*g,.85*h+.15*d,np.zeros(n) if self.kind=="iid" else h])
        mean=np.column_stack((y,-y))
        epsilon=self.rng.normal(0,.28 if self.kind=="iid" and phase>0 else .045,mean.shape)
        outcome=np.clip(mean+epsilon,-1.5,1.5)
        return [{"x":a,"paired":b,"mean":c,"scope":int(k)}
                for a,b,c,k in zip(x.tolist(),outcome.tolist(),mean.tolist(),causes,strict=True)]
