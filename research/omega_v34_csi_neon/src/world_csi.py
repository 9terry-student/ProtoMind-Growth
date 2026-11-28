"""Continuous CPU sensorimotor stream; hidden schedule is evaluator-only."""
from common_csi import seed
import numpy as np

KINDS=("linear","nonlinear","dynamic")
ORDINARY=np.array([-.5,0.,.5])
ACTIONS=np.array([-1.,-.5,0.,.5,1.])


def design(x,kind):
    x=np.asarray(x)
    s=x[...,0:4]
    a=x[...,4:5]
    o=np.ones_like(a)
    basic=[o,s,a,s*a]
    if kind=="linear":
        return np.concatenate(basic,axis=-1)
    interaction=[s[...,i:i+1]*s[...,j:j+1] for i in range(4) for j in range(i,4)]
    extra=[np.sin(np.pi*s),np.cos(np.pi*s),s*a*a,np.sin(np.pi*s)*a,a*a,*interaction]
    if kind=="nonlinear":
        return np.concatenate(basic+extra,axis=-1)
    h=x[...,5:9]
    previous=x[...,9:11]
    return np.concatenate(basic+extra+[h,previous,h*a,previous*a,s*previous[...,1:2]],axis=-1)


def dims(kind):
    return design(np.zeros((1,11)),kind).shape[1]


class World:
    def __init__(self,family,root,variant=0):
        self.family,self.root,self.variant=family,root,variant
        g=np.random.default_rng(seed("csi-hidden-law",root,family))
        self.U=np.linalg.qr(g.normal(size=(10,10)))[0][:,1:3]
        self.mix=g.normal(size=(4,4))*.52
        seq=(0,1,2,0,3,4,1,5,6,3,7,8,1,9,10,4,11,12,8)
        self.schedule=[(int(g.integers(68,109)),i) for i in seq]
        self.edges=np.cumsum([0]+[n for n,_ in self.schedule])
        self.states=[g.normal(size=3) for _ in range(19)]
        self.states[17]=(self.states[0]+self.states[4])/np.sqrt(2)
        self.fresh=[g.normal(size=dims("dynamic")) for _ in range(19)]

    def mechanism(self,z,k):
        a=z[...,4]
        s=z[...,:4]
        x=s@self.mix
        h=z[...,5:9]
        v=self.states[k]
        fam=self.family
        if fam=="null":
            return np.zeros_like(a)
        if fam=="independent" or (fam=="partial" and k%3==2):
            return .56*(design(z,"dynamic")@self.fresh[k])/np.sqrt(dims("dynamic"))
        if fam=="linear":
            return .40*(design(z,"linear")@self.U@v[:2])
        if fam=="dynamic":
            u=np.stack((np.tanh(1.5*h[...,1]+.6*a),h[...,2]*a,z[...,10]*(.45+a)),axis=-1)
        else:
            u=np.stack((np.sin(1.9*x[...,0])*(.4+a),np.tanh(1.35*x[...,1]*x[...,2]),
                        np.cos(2*x[...,3])*(.6-a)),axis=-1)
        value=.36*(u@v)
        if fam=="alias":
            value=value+self.variant*.55*a*(a*a-.25)
        return value

    def packet(self):
        rng=np.random.default_rng(seed("csi-hidden-life",self.root,self.family))
        cursor=0
        sensor=np.zeros(4); previous_y=previous_a=0.
        for j,(length,k) in enumerate(self.schedule):
            for i in range(length):
                nxt=np.clip(.58*sensor+rng.normal(0,.47,4),-1,1)
                action=float(rng.choice(ORDINARY))
                raw=np.r_[nxt,action,sensor,previous_a,previous_y]
                mu=self.mechanism(raw,k)
                if self.family=="dynamic" and j>0 and i<12:
                    w=i/12
                    mu=w*mu+(1-w)*self.mechanism(raw,self.schedule[j-1][1])
                y=float(np.clip(mu+rng.normal(0,.14 if self.family=="null" else .045),-1,1))
                yield raw,y
                cursor+=1
                sensor=nxt
                previous_y,previous_a=y,action

    def panel(self,seed_key,k,count,intervention=False):
        rng=np.random.default_rng(seed("csi-independent-panel",self.root,self.family,seed_key))
        sensor=rng.uniform(-1,1,(count,4))
        prior=np.clip(.55*sensor+rng.normal(0,.45,(count,4)),-1,1)
        action=rng.choice(np.array([-1.,1.]) if intervention else ORDINARY,count)
        raw=np.column_stack((sensor,action,prior,rng.choice(ORDINARY,count),rng.uniform(-.6,.6,count)))
        return raw,np.clip(self.mechanism(raw,k)+rng.normal(0,.14 if self.family=="null" else .045,count),-1,1)
